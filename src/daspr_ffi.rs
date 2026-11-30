//! In-process C++ FFI bridge to the vendored `dASPR` side-chain packer.
//!
//! Loads `dun2010_mirror.bin` once per process into immutable shared memory
//! (`OnceLock<RwLock<HashMap<PathBuf, Arc<LoadedRotLib>>>>`) and packs chains
//! or bundles directly in RAM into [`ScoredStructure`] without spawning
//! subprocesses, creating temporary files, or round-tripping PDB text.

#[cfg(has_embedded_daspr)]
use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
#[cfg(has_embedded_daspr)]
use std::sync::{Arc, OnceLock, RwLock};

#[cfg(has_embedded_daspr)]
use crate::energy::{ScoredAtom, ScoredChain, ScoredResidue};
use crate::energy::ScoredStructure;
use crate::geometry::Chain;
use crate::input::Sequence;
use crate::sidechain::{DasprConfig, SidechainError};

#[cfg(has_embedded_daspr)]
mod ffi {
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int};

    #[repr(C)]
    pub(super) struct DasprRotLib {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct DasprBackboneRes {
        pub chain_id: c_char,
        pub seq_id: i32,
        pub target_aa_case: c_char,
        pub n: [f64; 3],
        pub ca: [f64; 3],
        pub c: [f64; 3],
        pub o: [f64; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct DasprPackedAtom {
        pub chain_id: c_char,
        pub seq_id: i32,
        pub res_name: [c_char; 4],
        pub atom_name: [c_char; 5],
        pub element: [c_char; 3],
        pub pos: [f64; 3],
    }

    #[repr(C)]
    pub(super) struct DasprPackedResult {
        pub atoms: *mut DasprPackedAtom,
        pub count: usize,
    }

    unsafe extern "C" {
        fn daspr_rotlib_load(
            rotlib_path: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut DasprRotLib;
        fn daspr_rotlib_free(lib: *mut DasprRotLib);
        fn daspr_pack_memory(
            lib: *const DasprRotLib,
            residues: *const DasprBackboneRes,
            n_res: usize,
            out: *mut DasprPackedResult,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        fn daspr_result_free(res: *mut DasprPackedResult);
    }

    pub(super) struct LoadedRotLib {
        ptr: *mut DasprRotLib,
    }

    // SAFETY: `DasprRotLib` contains an immutable `std::vector<uint8_t>` once loaded
    // and is only read through `const DasprRotLib*` during packing.
    unsafe impl Send for LoadedRotLib {}
    unsafe impl Sync for LoadedRotLib {}

    impl LoadedRotLib {
        pub(super) fn load(path: &std::path::Path) -> Result<Self, String> {
            let path_str = path.to_string_lossy();
            let c_path = CString::new(path_str.as_ref())
                .map_err(|_| "rotamer library path contains interior NUL byte".to_string())?;
            let mut err_buf = [0 as c_char; 512];
            let ptr = unsafe {
                daspr_rotlib_load(c_path.as_ptr(), err_buf.as_mut_ptr(), err_buf.len())
            };
            if ptr.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(msg);
            }
            Ok(Self { ptr })
        }

        pub(super) fn as_ptr(&self) -> *const DasprRotLib {
            self.ptr as *const DasprRotLib
        }
    }

    impl Drop for LoadedRotLib {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    daspr_rotlib_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    pub(super) fn pack_raw(
        lib: &LoadedRotLib,
        residues: &[DasprBackboneRes],
    ) -> Result<Vec<DasprPackedAtom>, String> {
        let mut out = DasprPackedResult {
            atoms: std::ptr::null_mut(),
            count: 0,
        };
        let mut err_buf = [0 as c_char; 512];
        let status = unsafe {
            daspr_pack_memory(
                lib.as_ptr(),
                residues.as_ptr(),
                residues.len(),
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            if !out.atoms.is_null() {
                unsafe {
                    daspr_result_free(&mut out);
                }
            }
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }
        let slice = unsafe { std::slice::from_raw_parts(out.atoms, out.count) };
        let vec = slice.to_vec();
        unsafe {
            daspr_result_free(&mut out);
        }
        Ok(vec)
    }

    pub(super) fn c_str_to_string(buf: &[c_char]) -> String {
        let bytes: Vec<u8> = buf
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Returns `true` when the embedded C++ `dASPR` FFI library was compiled into this binary.
pub fn is_embedded_ffi_compiled() -> bool {
    cfg!(has_embedded_daspr)
}

/// Resolves the `dun2010_mirror.bin` rotamer library path for embedded FFI packing.
///
/// Search order:
/// 1. `config.rotlib_path`
/// 2. `DASPR_ROTLIB` or `FASPR_ROTLIB` environment variables
/// 3. `./dun2010_mirror.bin`
/// 4. `./third_party/dASPR/dun2010_mirror.bin`
/// 5. `$CARGO_MANIFEST_DIR/third_party/dASPR/dun2010_mirror.bin`
/// 6. `$HOME/dASPR/dun2010_mirror.bin`
pub fn resolve_rotlib_path(config: &DasprConfig) -> Result<PathBuf, SidechainError> {
    if let Some(p) = &config.rotlib_path {
        if p.is_file() {
            return Ok(p.clone());
        }
        return Err(SidechainError::DasprNotFound(format!(
            "configured rotlib '{}' does not exist",
            p.display()
        )));
    }
    for var in ["DASPR_ROTLIB", "FASPR_ROTLIB"] {
        if let Ok(val) = env::var(var)
            && !val.trim().is_empty()
        {
            let p = PathBuf::from(&val);
            if p.is_file() {
                return Ok(p);
            }
            return Err(SidechainError::DasprNotFound(format!(
                "{var}='{val}' does not exist"
            )));
        }
    }

    let mut candidates = vec![
        PathBuf::from("dun2010_mirror.bin"),
        PathBuf::from("third_party/dASPR/dun2010_mirror.bin"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("third_party")
            .join("dASPR")
            .join("dun2010_mirror.bin"),
    ];
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("dun2010_mirror.bin"));
    }
    if let Ok(home) = env::var("HOME") {
        candidates.push(Path::new(&home).join("dASPR").join("dun2010_mirror.bin"));
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Ok(found);
    }
    Err(SidechainError::DasprNotFound(
        "cannot locate dun2010_mirror.bin (pass --rotlib or set DASPR_ROTLIB)".to_string(),
    ))
}

#[cfg(has_embedded_daspr)]
static ROTLIB_CACHE: OnceLock<RwLock<HashMap<PathBuf, Arc<ffi::LoadedRotLib>>>> = OnceLock::new();

#[cfg(has_embedded_daspr)]
fn get_or_load_rotlib(path: &Path) -> Result<Arc<ffi::LoadedRotLib>, SidechainError> {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let cache = ROTLIB_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = cache.read()
        && let Some(lib) = guard.get(&canonical)
    {
        return Ok(Arc::clone(lib));
    }
    let loaded = Arc::new(
        ffi::LoadedRotLib::load(&canonical).map_err(SidechainError::DasprFailed)?,
    );
    let mut guard = cache
        .write()
        .map_err(|_| SidechainError::DasprFailed("rotlib cache lock poisoned".to_string()))?;
    let entry = guard.entry(canonical).or_insert_with(|| loaded);
    Ok(Arc::clone(entry))
}

#[cfg(has_embedded_daspr)]
fn pick_ref_pos(atoms: &[ScoredAtom]) -> nalgebra::Point3<f64> {
    atoms
        .iter()
        .find(|a| a.atom_name == "CA")
        .unwrap_or(&atoms[0])
        .pos
}

/// Packs one or more backbone [`Chain`]s directly in memory using embedded `dASPR` C++ FFI
/// and returns a complete [`ScoredStructure`] including `ACE`, `OXT`, and `NH2` terminal caps.
#[cfg(has_embedded_daspr)]
pub fn pack_chains_in_memory(
    chains: &[&Chain],
    sequences: &[Sequence],
    config: &DasprConfig,
) -> Result<ScoredStructure, SidechainError> {
    if chains.len() != sequences.len() {
        return Err(SidechainError::ChainCountMismatch {
            chains: chains.len(),
            sequences: sequences.len(),
        });
    }
    if chains.is_empty() {
        return Err(SidechainError::EmptyStructure);
    }

    let mut total_res = 0usize;
    for (chain, seq) in chains.iter().zip(sequences.iter()) {
        if chain.residues.len() != seq.len() {
            return Err(SidechainError::ResidueCountMismatch {
                chain_id: chain.chain_id,
                residues: chain.residues.len(),
                sequence_len: seq.len(),
            });
        }
        total_res += chain.residues.len();
    }
    if total_res == 0 {
        return Err(SidechainError::EmptyStructure);
    }

    let rotlib_path = resolve_rotlib_path(config)?;
    let lib = get_or_load_rotlib(&rotlib_path)?;

    let mut bb_residues = Vec::with_capacity(total_res);
    for (chain, seq) in chains.iter().zip(sequences.iter()) {
        for (res, spec) in chain.residues.iter().zip(seq.residues.iter()) {
            let aa_case = spec.residue.case_char(spec.chirality);
            bb_residues.push(ffi::DasprBackboneRes {
                chain_id: chain.chain_id as std::os::raw::c_char,
                seq_id: res.seq_id as i32,
                target_aa_case: aa_case as std::os::raw::c_char,
                n: [res.n.x, res.n.y, res.n.z],
                ca: [res.ca.x, res.ca.y, res.ca.z],
                c: [res.c.x, res.c.y, res.c.z],
                o: [res.o.x, res.o.y, res.o.z],
            });
        }
    }

    let raw_atoms = ffi::pack_raw(&lib, &bb_residues).map_err(SidechainError::DasprFailed)?;

    let mut scored_chains: Vec<ScoredChain> = Vec::with_capacity(chains.len());
    let mut atom_cursor = 0usize;

    for chain in chains {
        let mut residues: Vec<ScoredResidue> = Vec::with_capacity(chain.residues.len() + 2);
        if let Some(ace) = &chain.n_cap {
            residues.push(ScoredResidue {
                seq_id: ace.seq_id as i32,
                res_name: "ACE".to_string(),
                atoms: vec![
                    ScoredAtom {
                        atom_name: "CH3".to_string(),
                        element: "C".to_string(),
                        pos: ace.ch3,
                    },
                    ScoredAtom {
                        atom_name: "C".to_string(),
                        element: "C".to_string(),
                        pos: ace.c,
                    },
                    ScoredAtom {
                        atom_name: "O".to_string(),
                        element: "O".to_string(),
                        pos: ace.o,
                    },
                ],
                reference_pos: ace.c,
            });
        }

        let expected_len = chain.residues.len();
        for (r_idx, orig_res) in chain.residues.iter().enumerate() {
            let target_seq_id = orig_res.seq_id as i32;
            let target_chain = chain.chain_id as u8;
            let mut res_atoms = Vec::with_capacity(14);
            let mut res_name = String::new();

            while atom_cursor < raw_atoms.len() {
                let a = &raw_atoms[atom_cursor];
                if (a.chain_id as u8) != target_chain || a.seq_id != target_seq_id {
                    break;
                }
                if res_name.is_empty() {
                    res_name = ffi::c_str_to_string(&a.res_name);
                }
                let atom_name = ffi::c_str_to_string(&a.atom_name);
                let element = ffi::c_str_to_string(&a.element);
                res_atoms.push(ScoredAtom {
                    atom_name,
                    element,
                    pos: nalgebra::Point3::new(a.pos[0], a.pos[1], a.pos[2]),
                });
                atom_cursor += 1;
            }

            if res_atoms.is_empty() {
                return Err(SidechainError::DasprFailed(format!(
                    "dASPR FFI returned no atoms for chain {} residue {}",
                    chain.chain_id, target_seq_id
                )));
            }
            if r_idx + 1 == expected_len
                && let Some(oxt) = orig_res.oxt
            {
                res_atoms.push(ScoredAtom {
                    atom_name: "OXT".to_string(),
                    element: "O".to_string(),
                    pos: oxt,
                });
            }
            let reference_pos = pick_ref_pos(&res_atoms);
            residues.push(ScoredResidue {
                seq_id: target_seq_id,
                res_name,
                atoms: res_atoms,
                reference_pos,
            });
        }

        if let Some(nh2) = &chain.c_cap {
            residues.push(ScoredResidue {
                seq_id: nh2.seq_id as i32,
                res_name: "NH2".to_string(),
                atoms: vec![ScoredAtom {
                    atom_name: "N".to_string(),
                    element: "N".to_string(),
                    pos: nh2.n,
                }],
                reference_pos: nh2.n,
            });
        }

        scored_chains.push(ScoredChain {
            chain_id: chain.chain_id,
            residues,
        });
    }

    Ok(ScoredStructure {
        chains: scored_chains,
    })
}

/// Fallback stub when `embedded-daspr` is disabled at compile time.
#[cfg(not(has_embedded_daspr))]
pub fn pack_chains_in_memory(
    _chains: &[&Chain],
    _sequences: &[Sequence],
    _config: &DasprConfig,
) -> Result<ScoredStructure, SidechainError> {
    Err(SidechainError::DasprNotFound(
        "embedded dASPR FFI is not compiled in this build; use subprocess backend or enable --features embedded-daspr".to_string(),
    ))
}
