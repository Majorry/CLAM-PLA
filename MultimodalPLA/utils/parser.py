import argparse

__all__ = ['parse_args']

def parse_args():

    parser = argparse.ArgumentParser(description='CSI project PyTorch Training')
    # -----------------------------file name-----------------------
    parser.add_argument('--user', type=int, default=45, help="Number of classes")

    parser.add_argument('-f', '--feature_organization', type=str, choices=[
        'reverse_m+gasf_m+gadf_m', 'reverse_m+gasf_p+gadf_p', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_m',
        'reverse_m+gadf_m', 'reverse_p+gadf_p', 'reverse_m+gadf_p'],
                        default='reverse_m+gasf_m', help='特征组织形式')

    parser.add_argument('--data_split', default='random', type=str, choices=['random', 'sequence', '2_1','3_1', '4_1', '5_1', '6_1'])
    parser.add_argument('--range', type=str, choices=['aap1_900', 'aap1_600', 'aap1_300', 'aap2_900', 'aap2_600', 'aap2_300', 'oats_400', 'oats_200', 'oats_100', 'oats_50'])
    parser.add_argument('--save_pt', action='store_true', default=False, help="Save best model")

    # -------------------------------------------------------------
    parser.add_argument('-b', '--batch_size', default=32, type=int, help="Batch size for training")
    parser.add_argument('-e', '--epochs', default=100, type=int, help="Number of epochs")
    parser.add_argument('--model', choices=['mvfusionnetv1', 'mvfusionnetv2'], help="Choose the model")
    parser.add_argument('--scheduler', type=str, default='const', choices=['cosine', 'const'], help="Choose the scheduler")
    parser.add_argument('--lr', type=float, default=2e-4, help="Learning rate")

    parser.add_argument('--wd', type=float, default=1e-3, help="Weight_Decay")
    #-------------------------------------------------------------------------------------------------------------------

    parser.add_argument('--pretrained', type=str, default=None,
                        help='using locally pre-trained model. The path of pre-trained model should be given')
    parser.add_argument('--evaluate', dest='evaluate', action='store_true',
                        help='evaluate model on test dataset')
    parser.add_argument('-w', '--num_workers', type=int, metavar='N', required=False, default=2,
                        help='number of data loading workers')
    parser.add_argument('--resume', type=str, metavar='PATH', default=None,
                        help='path to latest checkpoint (default: none)')
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--pin_memory', action='store_true', default = True, help='Enable pin memory for DataLoader')
    parser.add_argument('--gpu', default=None, type=int,
                        help='GPU id to use.')
    parser.add_argument('--cpu', action='store_true',
                        help='disable GPU training (default: False)')
    parser.add_argument('--cpu-affinity', default=None, type=str,
                        help='CPU affinity, like "0xffff"')

    return parser.parse_args()
