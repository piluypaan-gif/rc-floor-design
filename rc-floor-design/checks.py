# checks.py
# 本文件用于检查输入参数是否合理

def check_positive_number(name, value):
    """
    检查某个参数是否为正数。
    name: 参数名称
    value: 参数值
    """
    if value <= 0:
        print(f"错误：{name} 必须大于 0，目前为 {value}")
        return False
    return True


def check_basic_data(project_data, load_data, material_data, factor_data):
    """
    对基础参数做最简单的检查。
    现在只检查是否为正数，不做结构计算。
    """
    ok = True

    ok = check_positive_number("楼盖平面尺寸 L1", project_data["楼盖平面尺寸_L1_m"]) and ok
    ok = check_positive_number("楼盖平面尺寸 L2", project_data["楼盖平面尺寸_L2_m"]) and ok
    ok = check_positive_number("板跨度", project_data["板跨度_m"]) and ok
    ok = check_positive_number("板厚", project_data["板厚_mm"]) and ok

    ok = check_positive_number("楼面活荷载", load_data["楼面活荷载_kN_m2"]) and ok
    ok = check_positive_number("混凝土强度 fc", material_data["fc_N_mm2"]) and ok
    ok = check_positive_number("结构安全系数 gamma0", factor_data["结构安全系数_gamma0"]) and ok

    return ok