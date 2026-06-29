# state_manager.py
# 管理 Streamlit 平台中的参数状态
# 作用：让用户输入的参数能被各个页面共同使用

import copy
import streamlit as st

from data_defaults import (
    DEFAULT_PROJECT,
    DEFAULT_LOAD,
    DEFAULT_MATERIAL,
    DEFAULT_FACTORS,
)


def init_app_state():
    """
    初始化平台参数。
    如果 session_state 中还没有参数，则写入默认参数。
    """
    if "project_data" not in st.session_state:
        st.session_state["project_data"] = copy.deepcopy(DEFAULT_PROJECT)

    if "load_data" not in st.session_state:
        st.session_state["load_data"] = copy.deepcopy(DEFAULT_LOAD)

    if "material_data" not in st.session_state:
        st.session_state["material_data"] = copy.deepcopy(DEFAULT_MATERIAL)

    if "factor_data" not in st.session_state:
        st.session_state["factor_data"] = copy.deepcopy(DEFAULT_FACTORS)


def reset_app_state():
    """
    恢复默认参数。
    """
    st.session_state["project_data"] = copy.deepcopy(DEFAULT_PROJECT)
    st.session_state["load_data"] = copy.deepcopy(DEFAULT_LOAD)
    st.session_state["material_data"] = copy.deepcopy(DEFAULT_MATERIAL)
    st.session_state["factor_data"] = copy.deepcopy(DEFAULT_FACTORS)

    st.session_state.pop("layout_scheme", None)
    st.session_state.pop("layout_reason", None)
    st.session_state.pop("section_check_table", None)
    st.session_state.pop("section_confirmed", None)


def get_project_data():
    init_app_state()
    return st.session_state["project_data"]


def get_load_data():
    init_app_state()
    return st.session_state["load_data"]


def get_material_data():
    init_app_state()
    return st.session_state["material_data"]


def get_factor_data():
    init_app_state()
    return st.session_state["factor_data"]


def save_all_data(project_data, load_data, material_data, factor_data):
    """
    保存用户输入的全部参数。
    """
    st.session_state["project_data"] = project_data
    st.session_state["load_data"] = load_data
    st.session_state["material_data"] = material_data
    st.session_state["factor_data"] = factor_data

    # 参数修改后，原来已经应用的布置和截面结果可能失效
    st.session_state.pop("layout_scheme", None)
    st.session_state.pop("layout_reason", None)
    st.session_state.pop("section_check_table", None)
    st.session_state.pop("section_confirmed", None)