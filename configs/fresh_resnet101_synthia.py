custom_imports = dict(
    imports=['datasets', 'fresh.hook_resnet101', 'models.deeplabv3plus', 'train.segmentors', 'train.class_uniform',
             'train.transforms', 'train.hooks'],
    allow_failed_imports=False)
default_scope = 'mmseg'

num_classes = 19
crop_size = (768, 768)
norm_cfg = dict(type='SyncBN', requires_grad=True)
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
        type='ResNetFreSH',
        depth=101,
        in_channels=3,
        stem_channels=64,
        base_channels=64,
        num_stages=4,
        strides=(1, 2, 2, 1),
        dilations=(1, 1, 1, 2),
        out_indices=(0, 1, 2, 3),
        style='pytorch',
        deep_stem=False,
        avg_down=False,
        contract_dilation=False,
        frozen_stages=-1,
        norm_cfg=norm_cfg,
        norm_eval=False,
        init_cfg=dict(type='Pretrained', checkpoint='pretrained/resnet101-5d3b4d8f.pth'),
        fresh=fresh),
    decode_head=dict(
        type='DeepV3PlusHead',
        in_channels=[256, 2048],
        in_index=[0, 3],
        channels=256,
        aspp_dilations=(6, 12, 18),
        low_level_channels=48,
        dropout_ratio=0.0,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=True,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0, avg_non_ignore=True)),
    auxiliary_head=dict(
        type='DSNHead',
        in_channels=1024,
        in_index=2,
        channels=512,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=True,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4, avg_non_ignore=True)),
    style_consistency_weight=10.0,
    consistency_on='input',
    retrospection=dict(
        enabled=True,
        weight=0.005,
        distance='mse',
        layers=[3],
        layer_weights=[1.0],
        classes=[6, 7, 11, 12, 13, 14, 15, 16, 17, 18],
        scale_min_ratio=0.75),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomSizeAndCrop', crop_size=crop_size, scale_min=0.5, scale_max=2.0, pre_size=None, crop_nopad=False,
         pad_val=0, seg_pad_val=255),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomColorJitter', brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, prob=0.5),
    dict(type='RandomGaussianBlur', sigma_min=0.15, sigma_range=1.15),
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
    batch_size=4,
    num_workers=8,
    persistent_workers=False,
    drop_last=True,
    sampler=dict(type='ClassUniformSampler'),
    dataset=dict(
        type='ClassUniformDataset',
        num_classes=num_classes,
        class_uniform_pct=0.5,
        class_uniform_tile=1024,
        centroid_file='data/synthia/class_centroids_tile1024.json',
        skip_size_mismatch=True,
        nproc=8,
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

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=test_sets['cityscapes'])
test_evaluator = dict(type='ClassSubsetIoUMetric', iou_metrics=['mIoU'], eval_classes=eval_classes)
test_cfg = dict(type='TestLoop')
select_grid = dict(start=2000, end=40000, step=2000)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov=False))
param_scheduler = [
    dict(type='PolyLR', power=0.9, eta_min=0.0, by_epoch=False, begin=0, end=40001),
]
train_cfg = dict(type='IterBasedTrainLoop', max_iters=40000)
val_cfg = None
val_dataloader = None
val_evaluator = None

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000, max_keep_ckpts=-1,
                    save_optimizer=False, save_param_scheduler=False),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
custom_hooks = [dict(type='FreSHBankFillHook', num_data=2048, log_interval=500)]

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
randomness = dict(seed=304)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
