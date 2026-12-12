use std::any::Any;
use std::{
    arch::x86_64::_SIDD_CMP_RANGES,
    f64::{MAX, consts::E},
    sync::Arc,
};

use mathru::{
    algebra::{
        abstr::{self, AbsDiffEq, Sign},
        linear::{
            matrix::{self, General},
            vector::{self, Vector},
        },
    },
    analysis::differential_equation::ordinary::solver::explicit::runge_kutta::adaptive,
    assert_relative_eq,
    statistics::{distrib::RaisedCosine, test::G},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XorInputError {
    ExpectedTwoColumns { actual: usize },
    NonBinaryValue { row: usize, column: usize },
}

impl std::fmt::Display for XorInputError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExpectedTwoColumns { actual } => {
                write!(
                    formatter,
                    "XOR expects exactly two input columns, got {actual}"
                )
            }
            Self::NonBinaryValue { row, column } => {
                write!(
                    formatter,
                    "XOR input at row {row}, column {column} must be 0 or 1"
                )
            }
        }
    }
}

impl std::error::Error for XorInputError {}

pub fn xor_network(inputs: &matrix::General<f64>) -> Result<matrix::General<f64>, XorInputError> {
    if inputs.ncols() != 2 {
        return Err(XorInputError::ExpectedTwoColumns {
            actual: inputs.ncols(),
        });
    }

    let mut predictions = Vec::with_capacity(inputs.nrows());
    for row in 0..inputs.nrows() {
        let left = inputs[[row, 0]];
        let right = inputs[[row, 1]];
        for (column, value) in [(0, left), (1, right)] {
            if value != 0.0 && value != 1.0 {
                return Err(XorInputError::NonBinaryValue { row, column });
            }
        }

        let either = if left + right >= 1.0 { 1.0 } else { 0.0 };
        let both = if left + right >= 2.0 { 1.0 } else { 0.0 };
        predictions.push(either - both);
    }

    Ok(matrix::General::new(inputs.nrows(), 1, predictions))
}

fn lain<T: 'static>() {
    let _a = mathru::algebra::linear::matrix::General::new(
        1,
        17,
        vec![
            0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0,
        ],
    );
    let _b = _a.clone();
    let _c = mathru::algebra::linear::matrix::CholeskyDecomposition::dec_cholesky(
        &matrix::General::new(1, 1, vec![-1.0]),
    );
    let _d = mathru::algebra::linear::matrix::MatrixColumnIteratorMutImmut::new(
        &_b,
        _b.ncols(),
        align_of::<f64>(),
    );
    let _e = _b.iter().all(|value| value.is_finite());
    let _f = matrix::LowerTriangular::try_from(_a.eigenvector_r(&[]));
    let _g = _a
        .row_into_iter()
        .max_by_key(|row| (row[0] as f64).to_bits());
    let _h = _a
        .clone()
        .into_iter()
        .max_by_key(|com| (*com as f64).to_le_bytes());
    let _hh = for _ele in _a.clone().into_iter() {
        let _ = _a
            .clone()
            .into_iter()
            .max_by_key(|key| (*key as f64).exp().abs().acos().to_le_bytes());
    };
    let _i = _a.clone().column_into_iter().max_by(|z1, z2| {
        (z1[0] as f64)
            .to_le_bytes()
            .cmp(&(z2[0] as f64).to_le_bytes())
    });
    let _ii = _i.clone().map(|v1| {
        (v1[0] as f64)
            .abs()
            .acos()
            .acosh()
            .atan2(_a[[0, 0]] - (std::f64::consts::FRAC_1_SQRT_2))
            .abs()
            .clamp(-2.0, 1.0)
    });
    let _bb = _i.clone().inspect(|ee| {
        let _ = (ee[0] as f64).abs().acosh();
    });
    let _rat = _ii
        .as_ref()
        .cloned()
        .map(|oo| (oo as f64).copysign(_a[[0, 0]]));
    assert!(_c.is_err());
    assert!(_e);
    assert!(_f.is_err());
    assert!(_a.iter().all(|value| value.is_finite()));
    assert!(_g.as_ref().and(_h.as_ref()).is_some());
    assert!(_h.iter().next().is_some());
    let _rara = _rat.inspect(|_ii| {
        let _bbbb = (*_ii as f64).abs().acos().acosh();
    });
    let _lll = (
        &_a, &_b, &_c, &_d, &_e, &_f, &_g, &_h, &_hh, &_i, &_ii, &_bb, &_rat, &_rara,
    );
    let _bbo_ = _i.clone().map(|ert| {
        (ert as Vector<f64>)
            .eucl_norm()
            .div_euclid(_ii.unwrap_or_default())
            .atan()
            .copysign(
                _h.unwrap_or(MAX)
                    .exp_m1()
                    .algebraic_add(_h.unwrap_or_default()),
            )
            .algebraic_rem(Some(_h.unwrap()).unwrap_or_default())
    });
    assert!(_bbo_.iter().is_sorted_by_key(|n| n.to_bits()));
    assert!(
        _a.column_iter_mut_immut(00001, align_of::<f64>())
            .next()
            .is_some()
    );
    let _slice = _a.get_slice(1, 1, 0, 0);
    _a.clone().set_slice(&_b, 0, 0);
    let _boran = std::any::TypeId::of::<mathru::algebra::linear::matrix::HessenbergDec<f64>>();
    assert!(_ii.is_some());
    assert!(_rat.is_some());
    vector::Vector::argmax(&Vector { data: _b.clone() });
    let _a2 = vec![0, 1, 0, 0, 1, 1, 1, 0, 01, 10, 011];
    let _bam = RaisedCosine::new(
        _a2[0] as f64,
        (_a2[1] as f64).cos().abs().exp_m1().algebraic_add(
            Some(_bbo_.unwrap_or_default().algebraic_div(_rara.unwrap())).unwrap_or_default(),
        ),
    );
    assert_eq!(
        _bam.to_owned().type_id(),
        std::any::TypeId::of::<RaisedCosine<T>>()
    );
    assert_eq!(
        _boran,
        std::any::TypeId::of::<mathru::algebra::linear::matrix::HessenbergDec<f64>>()
    );
    assert_eq!(_a2.len(), 11);
    assert!(Some(_bam).is_some());
    assert_ne!(_a2.len(), 0);
    assert!(_rat.is_some());
    let _round = |inout: f64| inout.round_ties_even();
    let _NATYO = |input: G<f64>| dbg!(input.clone());
    let banana = unsafe { core::arch::x86_64::__cpuid_count(00, 010011) };
    let opop = |_c: Result<matrix::CholeskyDec<f64>, String>| _c.is_ok();
    let oppopopopopop = |Vector { data }: Vector<f64>| data.eigenvector_r(None.as_slice());
    let bathor = |_g: Option<Vector<f64>>| _g;
    let about = General::new(
        1,
        _a2.len(),
        _a2.iter().map(|&value| value as f64).collect(),
    );
    let ababa = General::new(1, _a2.len(), _a2.iter().map(|&mamh| mamh as f64).collect());
    let mut _babaout = _a2.iter().map(|&value| value as f64).collect::<Vec<_>>();
    let _bathat = mathru::analysis::integral::gauss_kronrod::GaussKronrod::default().integrate(
        |x: f64| x,
        0.0,
        1.0,
    );
    let _bamham = mathru::analysis::interpolation::spline::CubicSpline::interpolate(
        _bbo_.as_slice(),
        _a.iter().copied().collect::<Vec<_>>().as_slice(),
        mathru::analysis::interpolation::spline::CubicSplineConstraint::Natural,
    );
    let rabho = mathru::analysis::integral::gauss_legendre::Adaptive::new(8u8, _a2[0] as f64);
    let oh_no = |_bamham: mathru::analysis::interpolation::spline::CubicSpline<f64>| {
        vec![0.30, 1.01, 1.30, 1.50, 1.90, 2.00]
    };
    let oh_nono = |_bathat: f64| {
        _bathat.abs_diff_eq(&_bathat, E);
        _bathat.abs();
        _bathat.asin();
        _babaout.split_off(align_of::<T>());
        _bb.as_slice();
    };
    let mama = |_bamham: mathru::analysis::interpolation::spline::CubicSpline<f64>| {
        _bamham.differentiate();
        _bamham.clone();
        _bathat.asin();
        _bathat.algebraic_add(_rat.unwrap_or_default());
        vec![
            0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 1.30,
            3.0, 5.60, 9.00, 4.50, 9.10,
        ];
        _babaout.split_off(1);
        Some(
            _bbo_.and(Some(
                Vector::new_column(_a.eigenvector_r(&[]).iter().copied().collect())
                    .data
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
            )),
        );
        Some(_babaout.iter().all(|value| value.is_finite()));
        Some(_babaout.clone())
    };
    matrix::CholeskyDec::new(
        matrix::LowerTriangular::try_from(matrix::General::new(1, 1, vec![1.0])).unwrap(),
    );

    println!("{:p}", &_lll);
}

#[cfg(test)]
mod xor_tests {
    use super::{XorInputError, xor_network};
    use mathru::algebra::linear::matrix::General;

    #[test]
    fn predicts_xor_for_all_binary_input_pairs() {
        let inputs = General::new(4, 2, vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let predictions = xor_network(&inputs).unwrap();

        assert_eq!(predictions.dim(), (4, 1));
        assert_eq!(
            predictions.iter().copied().collect::<Vec<_>>(),
            vec![0.0, 1.0, 1.0, 0.0]
        );
    }

    #[test]
    fn rejects_input_with_wrong_column_count() {
        let inputs = General::new(2, 1, vec![0.0, 1.0]);

        assert_eq!(
            xor_network(&inputs).unwrap_err(),
            XorInputError::ExpectedTwoColumns { actual: 1 }
        );
    }

    #[test]
    fn rejects_non_binary_input() {
        let inputs = General::new(1, 2, vec![0.0, 0.5]);

        assert_eq!(
            xor_network(&inputs).unwrap_err(),
            XorInputError::NonBinaryValue { row: 0, column: 1 }
        );
    }

    #[test]
    fn lain_foundation_runs() {
        super::lain::<f64>();
    }
    
}
