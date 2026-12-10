#!/usr/bin/env python3
import inspect
import numpy as np
import ROOT
import hist
import boost_histogram as bh

ROOT.ROOT.EnableImplicitMT(8)

import narf
import narf.histutils as hu


def _book_boost_fallback(*args, **kwargs):
    src = inspect.getsource(hu._histo_boost).replace("if can_use_flat:", "if False:")
    ns = dict(hu.__dict__)
    exec(src, ns)
    return ns["_histo_boost"](*args, **kwargs)


def test_fill_flat_equivalence():
    df = ROOT.RDataFrame(10000)
    df = df.Define("x", "double((rdfentry_ % 100) * 0.1)")
    df = df.Define("y", "int(rdfentry_ % 4)")
    df = df.Define("b", "bool(rdfentry_ & 1)")
    df = df.Define("w", "double(1.5)")
    df = df.Define("wf", "float(1.5f)")
    # Sparse 1.0 baseline 2D tensor (exercises use_delta_base + 2D permutation)
    df = df.Define(
        "t_sparse_one",
        "Eigen::TensorFixedSize<double, Eigen::Sizes<32, 4>> t;"
        " t.setConstant(1.0); t(rdfentry_ % 32, rdfentry_ % 4) = 1.25; return t;",
    )
    # Sparse 0.0 baseline 1D tensor (exercises use_delta_base with ref == 0)
    df = df.Define(
        "t_sparse_zero",
        "Eigen::TensorFixedSize<double, Eigen::Sizes<20>> t;"
        " t.setZero(); t(rdfentry_ % 20) = 2.0; return t;",
    )
    # Dense 2D tensor (exercises is_permutation_tensor sequential target writes)
    df = df.Define(
        "t_dense_2d",
        "Eigen::TensorFixedSize<double, Eigen::Sizes<6, 4>> t;"
        " for (int i = 0; i < 6; ++i) for (int j = 0; j < 4; ++j)"
        "   t(i, j) = 1.0 + 0.01 * i + 0.001 * j + 1e-4 * (rdfentry_ % 7);"
        " return t;",
    )
    # Float32 2D tensor with Weight storage
    df = df.Define(
        "t_f32",
        "Eigen::TensorFixedSize<float, Eigen::Sizes<8, 2>> t;"
        " t.setConstant(1.0f); t(rdfentry_ % 8, 1) = 1.5f; return t;",
    )
    # Container (RVec) column with upper-edge boundary value (x == 10.0, overflow=False)
    df = df.Define(
        "vx",
        "ROOT::RVec<double>{double((rdfentry_ % 10)), double((rdfentry_ % 10) + 1.0)}",
    )

    axes = [
        hist.axis.Regular(10, 0.0, 10.0),
        hist.axis.Integer(0, 4),
        hist.axis.Boolean(),
    ]
    var_axis = [hist.axis.Variable([0.0, 2.0, 5.0, 10.0], overflow=False)]

    cases = [
        ("scalar_weight_perslot", axes, ["x", "y", "b", "w"], bh.storage.Weight(), False),
        ("scalar_weight_atomic", axes, ["x", "y", "b", "w"], bh.storage.Weight(), True),
        ("tensor_sparse_one_atomic", axes, ["x", "y", "b", "w", "t_sparse_one"], bh.storage.Double(), True),
        ("tensor_sparse_zero_atomic", axes, ["x", "y", "b", "w", "t_sparse_zero"], bh.storage.Double(), True),
        ("tensor_dense_2d_atomic", axes, ["x", "y", "b", "w", "t_dense_2d"], bh.storage.Double(), True),
        ("tensor_dense_2d_perslot", axes, ["x", "y", "b", "w", "t_dense_2d"], bh.storage.Weight(), False),
        ("tensor_f32_weight_atomic", axes, ["x", "y", "b", "wf", "t_f32"], bh.storage.Weight(), True),
        ("rvec_variable_nooverflow", var_axis, ["vx", "w"], bh.storage.Weight(), False),
    ]

    flat_res = []
    boost_res = []
    for name, ax, cols, stor, atomic in cases:
        flat_res.append(hu._histo_boost(df, f"f_{name}", ax, cols, storage=stor, force_atomic=atomic))
        boost_res.append(_book_boost_fallback(df, f"b_{name}", ax, cols, storage=stor, force_atomic=atomic))

    h_cat = hu._histo_boost(
        df, "f_intcat", [hist.axis.IntCategory([0, 1, 2, 3])], ["y", "w"], storage=bh.storage.Weight()
    )

    ROOT.RDF.RunGraphs(flat_res + boost_res + [h_cat])

    for (name, *_), hf, hb in zip(cases, flat_res, boost_res):
        vf = hf.GetValue().view(flow=True)
        vb = hb.GetValue().view(flow=True)
        if vf.dtype.names:
            dv = np.max(np.abs(vf["value"] - vb["value"]))
            de = np.max(np.abs(vf["variance"] - vb["variance"]))
            assert dv <= 1e-10 and de <= 1e-10, f"{name}: val diff {dv}, var diff {de}"
        else:
            dv = np.max(np.abs(vf - vb))
            assert dv <= 1e-10, f"{name}: diff {dv}"

    vc = h_cat.GetValue().view(flow=False)
    assert np.allclose(vc["value"], [3750.0] * 4)
    assert np.allclose(vc["variance"], [5625.0] * 4)

    # Verify growth=True falls through to boost path (which raises ValueError in convert_axis)
    try:
        hu._histo_boost(
            df, "f_grow", [hist.axis.Regular(10, 0.0, 10.0, growth=True)], ["x", "w"]
        )
        raise AssertionError("Expected ValueError for growth=True axis")
    except ValueError:
        pass

    print("testFillFlat OK")


if __name__ == "__main__":
    test_fill_flat_equivalence()
