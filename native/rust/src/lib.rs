use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::f32::consts::{PI, TAU};

#[inline]
fn blake2b_12_hex(input: &[u8]) -> String {
    let mut hasher = Blake2bVar::new(12).expect("valid 12-byte output size");
    hasher.update(input);
    let mut buf = [0u8; 12];
    hasher.finalize_variable(&mut buf).expect("finalize 12 bytes");
    let mut hex = String::with_capacity(24);
    for b in buf {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
}

#[inline]
fn wrap_diff(phase: f32, carrier: f32) -> f32 {
    let mut d = (phase - carrier + PI) % TAU;
    if d < 0.0 {
        d += TAU;
    }
    (d - PI).abs()
}

#[pyclass]
pub struct RustSparseOctreeGate {
    grid_size: usize,
    block_size: usize,
    coarse_dim: usize,
    omega: f32,
    fade: f32,
    coarse_tol: f32,
    fine_tol: f32,
    tick: usize,
    coarse_salience: Vec<f32>,
}

#[pymethods]
impl RustSparseOctreeGate {
    #[new]
    #[pyo3(signature = (grid_size=32, block_size=8, omega=0.25, fade=0.85, coarse_tol=0.14, fine_tol=0.18))]
    fn new(
        grid_size: usize,
        block_size: usize,
        omega: f32,
        fade: f32,
        coarse_tol: f32,
        fine_tol: f32,
    ) -> PyResult<Self> {
        if grid_size < 2 || block_size < 1 || grid_size % block_size != 0 {
            return Err(PyValueError::new_err(
                "Require grid_size divisible by block_size >= 1",
            ));
        }
        let coarse_dim = grid_size / block_size;
        let num_blocks = coarse_dim * coarse_dim * coarse_dim;
        Ok(Self {
            grid_size,
            block_size,
            coarse_dim,
            omega,
            fade,
            coarse_tol,
            fine_tol,
            tick: 0,
            coarse_salience: vec![0.0; num_blocks],
        })
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        field_phase: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<(Bound<'py, PyArray3<bool>>, usize, usize, usize, f32)> {
        let shape = field_phase.shape();
        let g = self.grid_size;
        if shape != [g, g, g] {
            return Err(PyValueError::new_err(format!(
                "Expected shape [{g}, {g}, {g}], got {:?}",
                shape
            )));
        }

        let slice = field_phase.as_slice()?;
        let t = self.tick;
        self.tick += 1;
        let carrier = (self.omega * (t as f32)) % TAU;

        let b = self.block_size;
        let c = self.coarse_dim;
        let stride_x = g * g;
        let stride_y = g;

        let mut fine_mask = vec![false; g * g * g];
        let mut coarse_active: usize = 0;
        let mut fine_evals: usize = 0;
        let mut active_voxels: usize = 0;

        for bx in 0..c {
            for by in 0..c {
                for bz in 0..c {
                    let block_idx = (bx * c + by) * c + bz;
                    let xs = bx * b;
                    let ys = by * b;
                    let zs = bz * b;

                    // Level 0: peak differential phase strain across macro-block
                    let mut peak: f32 = 0.0;
                    for dx in 0..b {
                        let base_x = (xs + dx) * stride_x;
                        for dy in 0..b {
                            let base_xy = base_x + (ys + dy) * stride_y + zs;
                            for dz in 0..b {
                                let d = wrap_diff(slice[base_xy + dz], carrier);
                                if d > peak {
                                    peak = d;
                                }
                            }
                        }
                    }

                    let blended = self.fade * self.coarse_salience[block_idx]
                        + (1.0 - self.fade) * peak;
                    self.coarse_salience[block_idx] = blended;
                    let eff = blended.max(peak);

                    // Level 1: subdivide ONLY if macro-block trips coarse_tol
                    if eff > self.coarse_tol {
                        coarse_active += 1;
                        fine_evals += b * b * b;
                        for dx in 0..b {
                            let base_x = (xs + dx) * stride_x;
                            for dy in 0..b {
                                let base_xy = base_x + (ys + dy) * stride_y + zs;
                                for dz in 0..b {
                                    let idx = base_xy + dz;
                                    if wrap_diff(slice[idx], carrier) > self.fine_tol {
                                        fine_mask[idx] = true;
                                        active_voxels += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let total_voxels = (g * g * g) as f32;
        let total_ops = ((c * c * c) + fine_evals) as f32;
        let reduction_pct = ((1.0 - total_ops / total_voxels) * 100.0 * 100.0).round() / 100.0;

        let arr = PyArray3::from_vec(py, fine_mask).reshape([g, g, g])?;
        Ok((
            arr,
            coarse_active,
            fine_evals,
            active_voxels,
            reduction_pct,
        ))
    }

    fn reset(&mut self) {
        self.tick = 0;
        self.coarse_salience.fill(0.0);
    }
}

#[pyclass]
pub struct RustWORMStore {
    leaf_hashes: Vec<String>,
    records_json: Vec<String>,
    tip_hash: String,
    log_prime_sum: f64,
}

#[pymethods]
impl RustWORMStore {
    #[new]
    fn new() -> Self {
        Self {
            leaf_hashes: Vec::new(),
            records_json: Vec::new(),
            tip_hash: "GENESIS_00000000".to_string(),
            log_prime_sum: 0.0,
        }
    }

    #[getter]
    fn count(&self) -> usize {
        self.leaf_hashes.len()
    }

    #[getter]
    fn tip_hash(&self) -> String {
        self.tip_hash.clone()
    }

    #[getter]
    fn chebyshev_index(&self) -> f64 {
        self.log_prime_sum
    }

    fn append_raw(&mut self, event_type: &str, prime_modulus: u64, canonical_payload: &str) -> String {
        let raw = format!(
            "{}|{}|{}|{}",
            self.tip_hash, event_type, prime_modulus, canonical_payload
        );
        let h = blake2b_12_hex(raw.as_bytes());
        self.leaf_hashes.push(h.clone());
        self.records_json.push(raw);
        self.tip_hash = h.clone();
        self.log_prime_sum += (prime_modulus.max(2) as f64).ln();
        h
    }

    fn merkle_root(&self) -> String {
        if self.leaf_hashes.is_empty() {
            return "EMPTY_MERKLE_00000000".to_string();
        }
        let mut level = self.leaf_hashes.clone();
        while level.len() > 1 {
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            let mut i = 0;
            while i < level.len() {
                let left = &level[i];
                let right = if i + 1 < level.len() { &level[i + 1] } else { left };
                let pair = format!("NODE|{}|{}", left, right);
                next.push(blake2b_12_hex(pair.as_bytes()));
                i += 2;
            }
            level = next;
        }
        level[0].clone()
    }

    fn prove_extent(&self, idx: usize) -> PyResult<(String, String, Vec<(String, String)>)> {
        if idx >= self.leaf_hashes.len() {
            return Err(PyIndexError::new_err("Extent index out of range"));
        }
        let leaf_hash = self.leaf_hashes[idx].clone();
        let mut level = self.leaf_hashes.clone();
        let mut siblings = Vec::new();
        let mut pos = idx;

        while level.len() > 1 {
            if pos % 2 == 0 {
                let sib = if pos + 1 < level.len() {
                    level[pos + 1].clone()
                } else {
                    level[pos].clone()
                };
                siblings.push(("R".to_string(), sib));
            } else {
                siblings.push(("L".to_string(), level[pos - 1].clone()));
            }
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            let mut i = 0;
            while i < level.len() {
                let left = &level[i];
                let right = if i + 1 < level.len() { &level[i + 1] } else { left };
                let pair = format!("NODE|{}|{}", left, right);
                next.push(blake2b_12_hex(pair.as_bytes()));
                i += 2;
            }
            level = next;
            pos /= 2;
        }

        Ok((leaf_hash, level[0].clone(), siblings))
    }
}

#[pymodule]
fn xmatch_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustSparseOctreeGate>()?;
    m.add_class::<RustWORMStore>()?;
    Ok(())
}
