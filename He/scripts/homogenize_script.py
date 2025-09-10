"""
Authors:
- Yingqi Jia (yingqij2@illinois.edu)
- Ke Liu (liuke@pku.edu.cn)
- Xiaojia Shelly Zhang (zhangxs@illinois.edu)

Sponsor:
- David C. Crawford Faculty Scholar Award from the Department of Civil and
  Environmental Engineering and Grainger College of Engineering at the
  University of Illinois

Citations:
- Jia, Y., Liu, K., Zhang, X.S., 2024. Modulate stress distribution with
  bio-inspired irregular architected materials towards optimal tissue support.
  Nature Communications 15, 4072. https://doi.org/10.1038/s41467-024-47831-2
- Jia, Y., Liu, K., Zhang, X.S., 2024. Topology optimization of irregular
  multiscale structures with tunable responses using a virtual growth rule.
  Computer Methods in Applied Mechanics and Engineering 425, 116864.
  https://doi.org/10.1016/j.cma.2024.116864
"""
import os
import numpy as np
from datetime import datetime
from homogenization.homogenization_2d import homogenized_elasticity_matrix_2d
from homogenization.homogenization_3d import homogenized_elasticity_matrix_3d


def save_keps_matrix(keps_matrix, dim, loop_num, precision=10):
    """保存所有Keps矩阵到同一个TXT文件（追加模式）"""
    # 创建保存目录（不存在则自动创建）
    save_dir = "keps_results"
    os.makedirs(save_dir, exist_ok=True)

    # 固定文件名（不再使用时间戳，确保所有结果写入同一个文件）
    filename = f"all_keps_{dim}d_results.txt"
    save_path = os.path.join(save_dir, filename)

    # 以追加模式打开文件（a+ 表示可读可写，不存在则创建）
    with open(save_path, "a+", encoding="utf-8") as f:
        # 写入当前循环的标识和时间
        f.write(f"===== Keps矩阵（{dim}D）- 第{loop_num + 1}次循环 =====")
        f.write(f" 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 写入矩阵数据（保留指定精度）
        np.savetxt(
            f,
            keps_matrix,
            fmt=f"%.{precision}f",
            delimiter="\t"
        )
        f.write("\n\n")  # 每个矩阵之间空两行，便于区分

    print(f"第{loop_num + 1}次Keps矩阵已追加至: {save_path}")

def homogenize_script(dim, loop_num):
    match dim:
        case 2:
            mesh_path = f"designs/2d/loop_{loop_num}/"
            mesh = np.load(os.path.join(mesh_path, f"fem_mesh_{loop_num}.npz"))
            nodes = mesh["nodes"]
            elements = mesh["elements"]
            mat_table = {
                "E": 2.3e6,
                "nu": 0.48,
                "PSflag": "PlaneStress",
                "RegMesh": False,
                "thickness": 1,
                "density": 1.2,
            }
            # 光敏树脂材料
            K_eps = homogenized_elasticity_matrix_2d(nodes, elements, mat_table)
            # 将每次循环的结果输出到文本文件
            file_path = 'He/designs/Keps/homogenized_results.txt'
            with open("homogenized_results.txt", "a") as f:
                f.write(f"K_eps_loop{loop_num+1}:\n")
                np.savetxt(f, K_eps.round(2), fmt="%.2f")  # 将K_eps矩阵保存为格式化的文本
                f.write("\n\n")
            print(f"K_eps_loop{loop_num+1} result saved.")
            print(K_eps.round(6))
            save_keps_matrix(K_eps, dim,loop_num)
            print("11")

if __name__ == "__main__":
    homogenize_script(dim=3)
