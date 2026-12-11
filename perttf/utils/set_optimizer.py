import math
from typing import Optional

import torch
from ..model.modules import AdversarialDiscriminator

def _embedding_parameter_ids(model):
    """ids of the parameters owned directly by an nn.Embedding / nn.EmbeddingBag (names are not reliable)."""
    return {
        id(parameter)
        for module in model.modules()
        if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag))
        for parameter in module.parameters(recurse=False)
    }


def _sparse_parameter_ids(model):
    """ids of the parameters flagged ``sparse_parameter_updates`` by the module that owns them.

    These are the tables with one row per perturbation: a row is only updated in the batches that happen to
    contain it. Modules opt in explicitly instead of being detected by type, because most embeddings here
    (gene tokens, value bins, batch labels) are indexed by every sample and so ARE updated densely.
    """
    return {
        id(parameter)
        for module in model.modules()
        if getattr(module, "sparse_parameter_updates", False)
        for parameter in module.parameters(recurse=False)
    }


def _split_sparse_parameters(model):
    """(sparsely updated parameters, everything else) over the parameters that require a gradient."""
    sparse_ids = _sparse_parameter_ids(model)
    sparse, other = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (sparse if id(parameter) in sparse_ids else other).append(parameter)
    return sparse, other


def create_optimizer_dict(model, device, config, num_batch_types = -1, *, steps_per_epoch: Optional[int] = None):
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp)
    DAB_separate_optim = True if config.dab_weight >0 else False

    # This maybe should be part of training code 
    if config.ADV and num_batch_types > 1:
        discriminator = AdversarialDiscriminator(
            d_model=config.layer_size, # embsize
            n_cls=num_batch_types,
        ).to(device)
        print(discriminator)
    else:
        discriminator = None

    optimizer_name = config.get('optimizer', 'adam').lower()
    eps = 1e-4 if config.amp else 1e-8
    # A perturbation embedding row is only updated in the batches that contain its perturbation, and its gradient
    # elements are routinely far below the amp eps of 1e-4. Adam's running moments decay between two updates of the
    # same row, so its step lr * m / (sqrt(v) + eps) is dominated by eps and comes out ~0: the table is frozen in all
    # but name, while weight decay keeps shrinking it. Give those tables their own, smaller eps. Densely updated
    # parameters -- the gene-token, value-bin and batch-label embeddings included -- keep the amp eps.
    sparse_embedding_eps = config.get('sparse_embedding_eps', 1e-8)
    optimizer_config = {'optimizer': optimizer_name, 'lr': config.lr}
    if optimizer_name in ('adam', 'adamw'):
        adam_class = torch.optim.Adam if optimizer_name == 'adam' else torch.optim.AdamW
        kwargs = {} if optimizer_name == 'adam' else {'weight_decay': config.get('weight_decay', 0.01)}
        sparse_params, other_params = _split_sparse_parameters(model)
        param_groups = [{'params': other_params}]
        if sparse_params:
            param_groups.append({'params': sparse_params, 'eps': sparse_embedding_eps})
        optimizer = adam_class(param_groups, lr=config.lr, eps=eps, **kwargs)
        optimizer_config.update(kwargs)
        if sparse_params:
            optimizer_config['sparse_embedding_eps'] = sparse_embedding_eps
    elif optimizer_name == 'muon':
        from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

        # RIN latents and attention-pool query are learned input vectors, not weights that transform an input;
        # rin_latent_optimizer='adam' gives them their own Adam group (lr = Adam-group lr x rin_latent_lr_multiplier).
        # Default 'muon' keeps them with the 2-D weights, as before.
        latent_optimizer = config.get('rin_latent_optimizer', 'muon')
        if latent_optimizer not in ('muon', 'adam'):
            raise ValueError("rin_latent_optimizer must be 'muon' or 'adam'")
        # rin_latent_weight_decay: the latents' own decay (they are embedding-like); with 'muon' they then get their own
        # Muon group. Unset: Muon latents share the Muon group, Adam latents take adam_weight_decay.
        latent_weight_decay = config.get('rin_latent_weight_decay', None)
        separate_latents = latent_optimizer == 'adam' or latent_weight_decay is not None
        latent_names = ('transformer_encoder.latents', 'transformer_encoder.pool_query')
        # thin_weights_optimizer='adam': 2-D weights with a side of 1 -- the (1, D) output rows of the decoders and the
        # (D, 1) value-encoder input column -- leave Muon (a rank-1 'orthogonalized' step is just a normalized
        # gradient) for their own Adam group with thin_weights_weight_decay. Default 'muon' as before.
        thin_optimizer = config.get('thin_weights_optimizer', 'muon')
        if thin_optimizer not in ('muon', 'adam'):
            raise ValueError("thin_weights_optimizer must be 'muon' or 'adam'")
        embedding_ids = _embedding_parameter_ids(model)
        muon_params, adam_params, latent_params, thin_params = [], [], [], []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if separate_latents and name in latent_names:
                latent_params.append(parameter)
            elif (thin_optimizer == 'adam' and parameter.ndim == 2 and min(parameter.shape) == 1
                  and id(parameter) not in embedding_ids):
                thin_params.append(parameter)
            elif parameter.ndim >= 2 and id(parameter) not in embedding_ids:
                muon_params.append(parameter)
            else:
                adam_params.append(parameter)
        if separate_latents and not latent_params:
            raise ValueError("rin_latent_optimizer='adam' / rin_latent_weight_decay set, but the model has no RIN latents")
        aux_lr_ratio = config.get('muon_aux_lr_ratio', 0.01)
        weight_decay = config.get('weight_decay', 0.01)
        # separate decoupled weight decay for the Muon (2-D weight) and Adam groups; both default to weight_decay
        muon_weight_decay = config.get('muon_weight_decay', weight_decay)
        adam_weight_decay = config.get('adam_weight_decay', weight_decay)
        param_groups = [
            {'params': muon_params, 'use_muon': True, 'lr': config.lr,
             'momentum': 0.95, 'weight_decay': muon_weight_decay},
            {'params': adam_params, 'use_muon': False, 'lr': config.lr * aux_lr_ratio,
             'betas': (0.9, 0.95), 'weight_decay': adam_weight_decay},
        ]
        if latent_params and latent_optimizer == 'adam':
            latent_lr_multiplier = config.get('rin_latent_lr_multiplier', 1.0)
            decay = adam_weight_decay if latent_weight_decay is None else latent_weight_decay
            param_groups.append({'params': latent_params, 'use_muon': False,
                                 'lr': config.lr * aux_lr_ratio * latent_lr_multiplier,
                                 'betas': (0.9, 0.95), 'weight_decay': decay})
            optimizer_config.update(rin_latent_optimizer='adam', rin_latent_lr_multiplier=latent_lr_multiplier,
                                    rin_latent_weight_decay=decay)
        elif latent_params:
            param_groups.append({'params': latent_params, 'use_muon': True, 'lr': config.lr,
                                 'momentum': 0.95, 'weight_decay': latent_weight_decay})
            optimizer_config.update(rin_latent_weight_decay=latent_weight_decay)
        if thin_params:
            thin_weight_decay = config.get('thin_weights_weight_decay', adam_weight_decay)
            param_groups.append({'params': thin_params, 'use_muon': False, 'lr': config.lr * aux_lr_ratio,
                                 'betas': (0.9, 0.95), 'weight_decay': thin_weight_decay})
            optimizer_config.update(thin_weights_optimizer='adam', thin_weights_weight_decay=thin_weight_decay)
        muon_class = MuonWithAuxAdam if torch.distributed.is_initialized() else SingleDeviceMuonWithAuxAdam
        optimizer = muon_class(param_groups)
        optimizer_config.update(muon_aux_lr_ratio=aux_lr_ratio, weight_decay=weight_decay,
                                muon_weight_decay=muon_weight_decay, adam_weight_decay=adam_weight_decay)
    else:
        raise ValueError(f'Unknown optimizer: {optimizer_name}')

    scheduler_name = config.get('scheduler', 'step')
    warmup_epochs = config.get('warmup_epochs', 0.0)
    if scheduler_name == 'step':
        if warmup_epochs != 0:
            raise ValueError('warmup_epochs requires scheduler="cosine"')
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=config.schedule_ratio)
        scheduler_interval = 'epoch'
    elif scheduler_name == 'cosine':
        if not 0 <= warmup_epochs < config.epochs:
            raise ValueError('Cosine scheduling requires 0 <= warmup_epochs < epochs')
        if steps_per_epoch is None:
            raise ValueError('Cosine scheduling requires steps_per_epoch=len(train_loader)')
        total_updates = config.epochs * steps_per_epoch
        warmup_updates = int(warmup_epochs * steps_per_epoch)

        def lr_multiplier(update: int) -> float:
            if update < warmup_updates:
                return 0.01 + 0.99 * update / warmup_updates
            progress = (update - warmup_updates) / (total_updates - warmup_updates)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        scheduler_interval = 'update'
        optimizer_config.update(updates_per_epoch=steps_per_epoch, total_updates=total_updates,
                                warmup_updates=warmup_updates)
    else:
        raise ValueError(f'Unknown scheduler: {scheduler_name}')
    optimizer_config.update(scheduler=scheduler_name, scheduler_interval=scheduler_interval,
                            warmup_epochs=warmup_epochs)

    if DAB_separate_optim:
        optimizer_dab = torch.optim.Adam(model.parameters(), lr=config.lr)
        scheduler_dab = torch.optim.lr_scheduler.StepLR(
            optimizer_dab, config.schedule_interval, gamma=config.schedule_ratio
        )
    else:
        optimizer_dab = None
        scheduler_dab = None

    if config.ADV:
        optimizer_E = torch.optim.Adam(model.parameters(), lr=config.lr_ADV)
        scheduler_E = torch.optim.lr_scheduler.StepLR(
            optimizer_E, config.schedule_interval, gamma=config.schedule_ratio
        )
        optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=config.lr_ADV)
        scheduler_D = torch.optim.lr_scheduler.StepLR(
            optimizer_D, config.schedule_interval, gamma=config.schedule_ratio
        )
    else:
        optimizer_E = None
        scheduler_E = None
        optimizer_D = None
        scheduler_D = None

    optimizer_dict={
        "scaler": scaler,
        "discriminator": discriminator,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scheduler_interval": scheduler_interval,
        "optimizer_config": optimizer_config,
        "optimizer_dab": optimizer_dab,
        "scheduler_dab": scheduler_dab,
        "optimizer_E": optimizer_E,
        "scheduler_E": scheduler_E,
        "optimizer_D": optimizer_D,
        "scheduler_D": scheduler_D,
        'DAB_separate_optim': DAB_separate_optim
    }
    return optimizer_dict
