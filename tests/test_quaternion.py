# 本文件用于测试四元数归一化、互转与方向余弦矩阵性质。

"""Quaternion unit tests."""

import numpy as np

from env.dynamics.quaternion import (
    euler_to_quat,
    quat_normalize,
    quat_to_dcm_body_to_inertial,
    quat_to_euler,
)


def test_quaternion_normalize():
    q = np.array([2.0, 0.0, 0.0, 0.0])
    qn = quat_normalize(q)
    assert np.isclose(np.linalg.norm(qn), 1.0)


def test_euler_quat_roundtrip_basic():
    psi, theta, gamma = np.deg2rad([0.0, -20.0, 0.0])
    q = euler_to_quat(psi, theta, gamma)
    e = quat_to_euler(q)
    assert np.allclose(e, np.array([psi, theta, gamma]), atol=1e-6)


def test_project_theta_gamma_near_vertical():
    psi, theta, gamma = np.deg2rad([0.0, -89.0, -10.0])
    q = euler_to_quat(psi, theta, gamma)
    e = quat_to_euler(q)
    assert np.isclose(e[1], theta, atol=1e-6)
    assert np.isclose(e[2], gamma, atol=1e-6)


def test_project_euler_exact_vertical_singularity():
    q = euler_to_quat(0.0, np.deg2rad(-90.0), 0.0)
    e = quat_to_euler(q)
    assert np.allclose(e, np.array([0.0, np.deg2rad(-90.0), 0.0]), atol=1e-6)


def test_dcm_orthogonality():
    q = euler_to_quat(np.deg2rad(15.0), np.deg2rad(-45.0), np.deg2rad(8.0))
    r = quat_to_dcm_body_to_inertial(q)
    ident = r.T @ r
    assert np.allclose(ident, np.eye(3), atol=1e-6)
