import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="CSI数据预处理脚本")
    parser.add_argument('--range', type=str, choices=['aap1_900', 'aap1_600', 'aap1_300', 'aap2_900', 'aap2_600', 'aap2_300', 'oats_400', 'oats_200', 'oats_100', 'oats_50'], default='aap1_300', help='用户划分范围')

    parser.add_argument('-f', '--feature_organization', type=str, choices=[
                        'reverse_m+gasf_m+gadf_m', 'reverse_m+gasf_p+gadf_p', 'reverse_p+gasf_p+gadf_p','reverse_m+gasf_m', 'reverse_m+gadf_m',
                         'reverse_p+gadf_p', 'reverse_m+gadf_p'],
                        default='reverse_m+gasf_m', help='特征组织形式')

    parser.add_argument('--normalization', type=str, choices=['none', 'minmax', 'standardize'], default='none',
                        help="选择归一化方法")

    parser.add_argument('--data_split', default='4_1', type=str, choices=['random', 'sequence', '2_1','3_1', '4_1', '5_1', '6_1'])

    parser.add_argument('--user', type=int, default=4, help="Number of classes")






    return parser.parse_args()