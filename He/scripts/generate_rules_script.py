from virtual_growth.pair_rules_2d import pair_rules_2d
from virtual_growth.pair_rules_3d import pair_rules_3d

def generate_rules_script(dim):
    if dim == 3:
        block_names = ["corner", "cross_line", "line", "plane_corner",
                       "cross", "plane_cross", "t", "t_line"]
        pair_rules_3d(block_names, d=0.2, m=1.2, n=0.0, num_elems_m=3,
                      path_name="virtual_growth_data/3d/")
    else:
        block_names = ["corner", "cross", "line", "skew", "t", "v", "x", "sine_cross", "sine_t"]
        pair_rules_2d(block_names, d=0.20, m=0.75, n=0.25, num_elems_d=4, num_elems_m=7,
                      path_name="virtual_growth_data/2d/")
        # 调用pair_ rules_2d函数