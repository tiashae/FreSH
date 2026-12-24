custom_imports = dict(
    imports=['datasets', 'fresh.hook_mitb5', 'models.daformer_head', 'train.segmentors', 'train.samplers',
             'train.hooks'],
    allow_failed_imports=False)
default_scope = 'mmseg'

num_classes = 19
crop_size = (512, 512)
norm_cfg = dict(type='BN', requires_grad=True)
img_norm = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

fresh = dict(
    channels=64,
    n_ac=4,
    manipulate=(1, 2, 3),
    s=3.0,
    rank=32,
    bank_capacity=2048,
    min_fit=1000,
    refit_every=500,
    gain_clip=(0.1, 10.0),
    eps=1e-8)

model = dict(
    type='FreSHEncoderDecoder',
    data_preprocessor=dict(type='SegDataPreProcessor', size=crop_size, pad_val=0, seg_pad_val=255),
    backbone=dict(
        type='MiTFreSH',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        patch_norm_eps=1e-5,
        sr_norm_eps=1e-5,
        init_cfg=dict(type='Pretrained', checkpoint='pretrained/mit_b5_mmseg.pth'),
        fresh_stage=0,
        fresh=fresh),
    decode_head=dict(
        type='DAFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        embed_dims=256,
        fusion_cfg=dict(sep=True, dilations=(1, 6, 12, 18), pool=False, act_cfg=dict(type='ReLU'),
                        norm_cfg=norm_cfg),
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    style_consistency_weight=10.0,
    consistency_on='logits',
    retrospection=dict(
        enabled=True,
        weight=0.005,
        distance='l2',
        layers=[3],
        layer_weights=[1.0],
        classes=[6, 7, 11, 12, 13, 14, 15, 16, 17, 18],
        scale_min_ratio=0.75),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=(1280, 760), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm),
    dict(type='PackSegInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 512), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='Normalize', **img_norm),
    dict(type='PackSegInputs'),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='RareClassSamplingDataset',
        enabled=True,
        stats_root='data/synthia',
        min_pixels=3000,
        class_temp=0.01,
        min_crop_ratio=0.5,
        dataset=dict(
            type='SynthiaDataset',
            data_root='data/synthia',
            data_prefix=dict(img_path='RGB', seg_map_path='GT/LABELS'),
            pipeline=train_pipeline)))

test_sets = dict(
    cityscapes=dict(
        type='CityscapesTargetDataset',
        data_root='data/cityscapes',
        data_prefix=dict(img_path='leftImg8bit/val', seg_map_path='gtFine/val'),
        pipeline=test_pipeline),
    bdd100k=dict(
        type='BDD100KTargetDataset',
        data_root='data/bdd100k',
        data_prefix=dict(img_path='images/10k/val', seg_map_path='labels/sem_seg/masks/val'),
        pipeline=test_pipeline),
    mapillary=dict(
        type='MapillaryTargetDataset',
        data_root='data/mapillary',
        data_prefix=dict(img_path='validation/images', seg_map_path='validation/labels'),
        pipeline=test_pipeline),
    wilddash=dict(
        type='WildDash2Dataset',
        data_root='data/wilddash2',
        data_prefix=dict(img_path='images', seg_map_path='labels'),
        pipeline=test_pipeline))
eval_classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 17, 18]

select_grid = dict(start=2000, end=40000, step=2000)

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=test_sets['cityscapes'])
test_evaluator = dict(type='ClassSubsetIoUMetric', iou_metrics=['mIoU'], eval_classes=eval_classes)
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-05, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(head=dict(lr_mult=10.0), pos_block=dict(decay_mult=0.0), norm=dict(decay_mult=0.0)),
        norm_decay_mult=0.0))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, end_factor=1.0, by_epoch=False, begin=0, end=1501),
    dict(type='PolyLR', power=1.0, eta_min=0.0, by_epoch=False, begin=0, end=40001),
]
train_cfg = dict(type='IterBasedTrainLoop', max_iters=40000)
val_cfg = None
val_dataloader = None
val_evaluator = None

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000, max_keep_ckpts=-1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
custom_hooks = [dict(type='FreSHBankFillHook', num_data=2048, log_interval=500)]

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
randomness = dict(seed=0)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
