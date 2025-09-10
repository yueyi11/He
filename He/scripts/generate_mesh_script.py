# scripts/generate_mesh_script.py
import numpy as np
import os
from homogenization.generate_fem_mesh_2d import generate_fem_mesh_2d
from homogenization.generate_fem_mesh_3d import generate_fem_mesh_3d

def generate_mesh_script(dim=2, loop_num=0):
    match dim:
        case 2:
            d, m, n = 0.20, 0.75, 0.25
            block_size = 2 * m
            data_path = "virtual_growth_data/2d/"
            # 读取对应loop_num的符号网格
            mesh_path = f"designs/2d/loop_{loop_num}/"
            symbolic_graph = np.load(os.path.join(mesh_path, f"symbolic_graph_{loop_num}.npy"))
            # 生成带loop_num的网格文件
            generate_fem_mesh_2d(
                symbolic_graph, block_size, data_path,
                mesh_path=mesh_path,  # 网格保存到对应loop的文件夹
                check_with_pyvista=True,
                save_mesh_name=f"fem_mesh_{loop_num}.npz"  # 网格文件名带编号
            )
        case 3:
            # 3D逻辑（略，类似修改）
            m, n = 1.2, 0.0
            block_size = 2 * m
            data_path = "virtual_growth_data/3d/"
            mesh_path = f"designs/3d/loop_{loop_num}/"
            symbolic_graph = np.load(os.path.join(mesh_path, f"symbolic_graph_{loop_num}.npy"))
            generate_fem_mesh_3d(
                symbolic_graph, block_size, data_path,
                mesh_path=mesh_path, check_with_pyvista=True
            )

if __name__ == "__main__":
    generate_mesh_script(dim=3)