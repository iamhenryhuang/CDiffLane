from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class AlphaFreezeHook(Hook):
    """Keep the head's learnable alpha schedule fixed for the first epochs.

    Paper supplementary A: "we fix the learnable parameter alpha at the initial
    stages and allow it to become learnable after the model acquires sufficient
    knowledge". The paper does not state how many epochs; `unfreeze_epoch` is
    the number of epochs (counted from 0) during which alpha stays fixed.
    """

    def __init__(self, unfreeze_epoch=3):
        self.unfreeze_epoch = unfreeze_epoch

    def before_train_epoch(self, runner):
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        frozen = runner.epoch < self.unfreeze_epoch
        if model.bbox_head.freeze_alpha != frozen:
            runner.logger.info(
                f"AlphaFreezeHook: epoch {runner.epoch + 1}, learned_alpha "
                f"{'frozen' if frozen else 'learnable'}"
            )
        model.bbox_head.freeze_alpha = frozen
