import os
import torch
import hydra
from tqdm import tqdm
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig

from utils_multi.result_utils import *
from utils_multi.camera import *
from utils_multi import dataloader_multi
from model import mobileVit_test23_xformer


def result_load(device, path_model, path_args):
    args = OmegaConf.load(path_args)

    if 'encoder_input' not in args.model.keys():
        args.model.encoder_input = 'multi'
    args.train.traintest_split = 'subject_independent'

    data_train, data_test, data_test_video, len_data = dataloader_multi.LoadDataset_Keypoint(args)
    model = mobileVit_test23_xformer.main_Net(args).to(device)

    # Load checkpoint correctly
    ckpt = torch.load(path_model, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    model_size = count_parameters(model)

    # Run evaluation
    test_loss, des_test, (y_target, y_pred) = test_keypoint(
        data_test, device, model, output_pred=True, output_temporal=True
    )

    return test_loss, des_test, (y_target, y_pred), model_size, args


@hydra.main(version_base=None, config_path="conf", config_name="config_inference")
def main(args: DictConfig) -> None:
    config = OmegaConf.to_container(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------- paths ----------
    path_save = config.get('path_save', '/home/raed/Documents/MVDoppler-Pose/outputs')
    path_model = config['path_model']
    path_args  = config['path_args']

    os.makedirs(path_save, exist_ok=True)
    print(f"Results will be saved to: {path_save}")

    # ---------- load model + run test ----------
    test_loss, des_test, (y_target, y_pred), model_size, _ = result_load(
        device, path_model, path_args
    )

    # ---------- print overall metrics ----------
    print("\n===== Overall Test Metrics =====")
    for k, v in test_loss.items():
        if hasattr(v, 'mean'):
            print(f"{k}: {v.mean():.4f}")
        else:
            print(f"{k}: {v}")
    print(f"Model size (params): {model_size}")
    print(f"Number of test samples: {len(des_test)}")
    print(f"y_pred shape: {y_pred.shape}")

    # ============================================================
    # DIAGNOSTIC: Print keys of des_test
    # ============================================================
    print("\n" + "="*70)
    print("KEYS IN des_test[0]:")
    print(list(des_test[0].keys()))
    print("\nFULL CONTENT OF FIRST SAMPLE:")
    for k, v in des_test[0].items():
        print(f"  {k:30s} : {v}")
    print("="*70 + "\n")
    # ============================================================

    # ---------- Distance-stratified metrics ----------
    print("\n===== Distance-stratified Metrics (Table 1 style) =====")
    results_by_distance = compute_metrics_by_distance(
        test_loss=test_loss,
        des_test=des_test,
        distance_key='loc_y',          # we will change this after seeing the real key
        verbose=True
    )

    # ---------- generate a few videos ----------
    max_videos = 5
    list_keypoint_start = [16, 36, 56, 76, 96, 116, 136, 156, 176, 196]

    num_sample = y_pred.shape[0]
    print(f"\nGenerating videos for first {min(max_videos, num_sample)} samples...")

    for i_sample in tqdm(range(min(max_videos, num_sample))):
        des = des_test[i_sample]
        name_episode = str(des.get('fname', des.get('Episode', f'sample{i_sample}'))).split('.')[0]
        name_subject = str(des.get('subject', des.get('ID', 'unknown')))
        name_pattern = str(des.get('pattern', des.get('class', 'unknown')))

        gt_path   = os.path.join(path_save, f"{name_episode}-{name_subject}-{name_pattern}-GT.mp4")
        pred_path = os.path.join(path_save, f"{name_episode}-{name_subject}-{name_pattern}-Pred.mp4")

        print(f"  [{i_sample}] Saving:\n    {gt_path}\n    {pred_path}")

        show3Dpose_fromradar_video(
            device, y_target[i_sample], list_keypoint_start,
            select_frame=5, path=gt_path
        )
        show3Dpose_fromradar_video(
            device, y_pred[i_sample], list_keypoint_start,
            select_frame=5, path=pred_path
        )

    print(f"\nDone. Check the folder: {path_save}")


if __name__ == '__main__':
    main()