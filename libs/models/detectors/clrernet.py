from mmdet.models.builder import DETECTORS
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.utils import get_root_logger
import torch.nn.functional as F
import torch
@DETECTORS.register_module()
class CLRerNet(SingleStageDetector):
    def __init__(
        self,
        backbone,
        neck,
        bbox_head,
        train_cfg=None,
        test_cfg=None,
        pretrained=None,
        init_cfg=None,
    ):
        """CLRerNet detector."""
        super(CLRerNet, self).__init__(
            backbone, neck, bbox_head, train_cfg, test_cfg, pretrained, init_cfg
        )

        self.num_timesteps = 100
    def forward_train(self, img, img_metas, **kwargs):
        """
        Args:
            img (Tensor): Input images of shape (N, C, H, W).
                Typically these should be mean centered and std scaled.
            img_metas (list[dict]): A List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                :class:`mmdet.datasets.pipelines.Collect`.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        super(SingleStageDetector, self).forward_train(img, img_metas)
        # Paper Alg. 1. Step indices 0..9 select the image degradation (backbone)
        # and map to head timesteps 0, 11, ..., 99; index 9 is the most degraded (T).
        batch_size = len(img_metas)
        device = self.bbox_head.device
        last_step = self.bbox_head.num_steps - 1
        # line 3: t ~ Uniform({1, ..., T})
        t = torch.randint(0, self.bbox_head.num_steps, (batch_size,), device=device)
        x_t = self.neck(self.backbone(img.detach(), t))  # line 4: I_t
        # line 1: I_T, used for the initial estimate A^0 inside the head
        with torch.no_grad():
            t_last = torch.full((batch_size,), last_step, device=device, dtype=torch.long)
            x_T = self.neck(self.backbone(img.detach(), t_last))
        losses = self.bbox_head.forward_train(
            x_T, x_t, t * self.bbox_head.step_interval, img_metas
        )
        return losses

    def forward_test(self, img, img_metas, **kwargs):
        """
        Single-image test without augmentation.
        Args:
            img (torch.Tensor): Input image tensor of shape (1, 3, height, width).
            img_metas (List[dict]): Meta dict containing image information.
        Returns:
            result_dict (List[dict]): Single-image result containing prediction outputs and
             img_metas as 'result' and 'metas' respectively.
        """
        assert (
            img.shape[0] == 1 and len(img_metas) == 1
        ), "Only single-image test is supported."
        img_metas[0]["batch_input_shape"] = tuple(img.size()[-2:])

        # Features only for the steps actually visited (test_cfg.num_steps_test).
        # test_cfg.image_degradation=False feeds the sharp image (step 0 zoom) to every
        # step, removing the resolution schedule at test time only; those features are
        # identical for all steps, so the backbone runs once and they are reused.
        steps = self.bbox_head.test_step_indices()
        degrade = self.bbox_head.test_cfg.get("image_degradation", True)
        if not getattr(self, "_logged_test_steps", False):
            get_root_logger().info(
                f"test steps {steps}, image degradation {'on' if degrade else 'off'}"
            )
            self._logged_test_steps = True

        def features(step):
            t = torch.full(
                (len(img_metas),), step, device=self.bbox_head.device, dtype=torch.long
            )
            return self.neck(self.backbone(img.detach(), t))

        if degrade:
            feat_list = [features(step) for step in steps]
        else:
            feat_list = [features(0)] * len(steps)
        # simple_test returns one result per sampling step; the final step is the prediction.
        output = self.bbox_head.simple_test(feat_list)
        result_dict = {
            "result": output[-1],
            "meta": img_metas[0],
        }
        return [result_dict]  # assuming batch size is 1