#include "daspr_ffi.h"
#include "Search.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <new>
#include <string>
#include <vector>

// Symbols referenced by legacy file-I/O methods in RotamerBuilder.cpp (unused in memory mode).
std::string PROGRAM_PATH = ".";
std::string ROTLIB2010 = "dun2010_mirror.bin";

struct DasprRotLib {
    std::vector<uint8_t> bytes;
};

namespace {

void write_err(char* err_buf, size_t err_cap, const char* msg) {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    std::snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown dASPR FFI error");
}

void copy_trimmed_token(const std::string& src, char* dst, size_t dst_cap) {
    if (dst_cap == 0) {
        return;
    }
    size_t start = 0;
    while (start < src.size() && std::isspace(static_cast<unsigned char>(src[start]))) {
        ++start;
    }
    size_t end = src.size();
    while (end > start && std::isspace(static_cast<unsigned char>(src[end - 1]))) {
        --end;
    }
    const size_t n = std::min(end - start, dst_cap - 1);
    if (n > 0) {
        std::memcpy(dst, src.data() + start, n);
    }
    dst[n] = '\0';
}

const char* initial_backbone_res_name(char aa_case) {
    if (aa_case == 'G') {
        return "GLY";
    }
    if (std::islower(static_cast<unsigned char>(aa_case))) {
        return "DAL";
    }
    return "ALA";
}

}  // namespace

extern "C" {

DasprRotLib* daspr_rotlib_load(const char* rotlib_path, char* err_buf, size_t err_cap) {
    if (rotlib_path == nullptr || rotlib_path[0] == '\0') {
        write_err(err_buf, err_cap, "rotlib_path is null or empty");
        return nullptr;
    }
    try {
        std::ifstream infile(rotlib_path, std::ios::in | std::ios::binary | std::ios::ate);
        if (!infile.is_open()) {
            std::string msg = std::string("cannot open rotamer library: ") + rotlib_path;
            write_err(err_buf, err_cap, msg.c_str());
            return nullptr;
        }
        const std::streampos file_size = infile.tellg();
        if (file_size <= 0) {
            write_err(err_buf, err_cap, "rotamer library file is empty or unreadable");
            return nullptr;
        }
        infile.seekg(0, std::ios::beg);
        DasprRotLib* lib = new DasprRotLib();
        lib->bytes.resize(static_cast<size_t>(file_size));
        if (!infile.read(reinterpret_cast<char*>(lib->bytes.data()), file_size)) {
            delete lib;
            write_err(err_buf, err_cap, "failed reading rotamer library bytes");
            return nullptr;
        }
        return lib;
    } catch (const std::exception& ex) {
        write_err(err_buf, err_cap, ex.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown exception loading rotamer library");
        return nullptr;
    }
}

void daspr_rotlib_free(DasprRotLib* lib) {
    delete lib;
}

int32_t daspr_pack_memory(
    const DasprRotLib* lib,
    const DasprBackboneRes* residues,
    size_t n_res,
    DasprPackedResult* out,
    char* err_buf,
    size_t err_cap
) {
    if (out != nullptr) {
        out->atoms = nullptr;
        out->count = 0;
    }
    if (lib == nullptr || lib->bytes.empty()) {
        write_err(err_buf, err_cap, "rotamer library handle is null");
        return -1;
    }
    if (residues == nullptr || n_res == 0 || out == nullptr) {
        write_err(err_buf, err_cap, "empty residue input or null output pointer");
        return -1;
    }

    try {
        Solution faspr;
        faspr.pdb.reserve(n_res);
        std::string target_seq;
        target_seq.reserve(n_res);

        static const char* kBackboneNames[4] = {" N  ", " CA ", " C  ", " O  "};
        for (size_t i = 0; i < n_res; ++i) {
            const DasprBackboneRes& src = residues[i];
            Residue r;
            r.name = initial_backbone_res_name(src.target_aa_case);
            r.chID = src.chain_id;
            r.pos = src.seq_id;
            r.ins = ' ';
            r.atNames.assign(kBackboneNames, kBackboneNames + 4);
            r.atTypes = "NCCO";
            r.xyz.resize(4);
            r.xyz[0] = {static_cast<float>(src.n[0]), static_cast<float>(src.n[1]), static_cast<float>(src.n[2])};
            r.xyz[1] = {static_cast<float>(src.ca[0]), static_cast<float>(src.ca[1]), static_cast<float>(src.ca[2])};
            r.xyz[2] = {static_cast<float>(src.c[0]), static_cast<float>(src.c[1]), static_cast<float>(src.c[2])};
            r.xyz[3] = {static_cast<float>(src.o[0]), static_cast<float>(src.o[1]), static_cast<float>(src.o[2])};
            faspr.pdb.push_back(std::move(r));
            target_seq.push_back(src.target_aa_case);
        }
        faspr.nres = static_cast<int>(n_res);

        faspr.LoadSeqFromString(target_seq);
        faspr.BuildSidechainFromBuffer(lib->bytes.data(), lib->bytes.size());

        bool has_variable_sites = false;
        for (int i = 0; i < faspr.nres; ++i) {
            if (faspr.nrots[i] > 0) {
                has_variable_sites = true;
                break;
            }
        }
        if (has_variable_sites) {
            faspr.CalcSelfEnergy();
            faspr.CalcPairEnergy();
            faspr.Search();
        } else {
            faspr.pdb = faspr.stru;
            faspr.stru.clear();
            faspr.sc.clear();
        }

        size_t total_atoms = 0;
        for (int i = 0; i < faspr.nres; ++i) {
            if (faspr.pdb[i].xyz.size() != faspr.pdb[i].atNames.size()) {
                write_err(err_buf, err_cap, "dASPR residue coordinate count mismatch");
                return -1;
            }
            total_atoms += faspr.pdb[i].atNames.size();
        }
        if (total_atoms == 0) {
            write_err(err_buf, err_cap, "dASPR produced zero output atoms");
            return -1;
        }

        DasprPackedAtom* atoms = new DasprPackedAtom[total_atoms];
        size_t cursor = 0;
        for (int i = 0; i < faspr.nres; ++i) {
            const Residue& res = faspr.pdb[i];
            for (size_t j = 0; j < res.atNames.size(); ++j) {
                DasprPackedAtom& dst = atoms[cursor++];
                dst.chain_id = res.chID;
                dst.seq_id = res.pos;
                copy_trimmed_token(res.name, dst.res_name, sizeof(dst.res_name));
                copy_trimmed_token(res.atNames[j], dst.atom_name, sizeof(dst.atom_name));
                if (j < res.atTypes.size() && res.atTypes[j] != ' ') {
                    dst.element[0] = res.atTypes[j];
                    dst.element[1] = '\0';
                } else if (dst.atom_name[0] != '\0') {
                    dst.element[0] = dst.atom_name[0];
                    dst.element[1] = '\0';
                } else {
                    dst.element[0] = 'C';
                    dst.element[1] = '\0';
                }
                dst.pos[0] = static_cast<double>(res.xyz[j][0]);
                dst.pos[1] = static_cast<double>(res.xyz[j][1]);
                dst.pos[2] = static_cast<double>(res.xyz[j][2]);
            }
        }

        out->atoms = atoms;
        out->count = cursor;
        return 0;
    } catch (const std::exception& ex) {
        write_err(err_buf, err_cap, ex.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown exception in daspr_pack_memory");
        return -1;
    }
}

void daspr_result_free(DasprPackedResult* res) {
    if (res != nullptr) {
        delete[] res->atoms;
        res->atoms = nullptr;
        res->count = 0;
    }
}

}  // extern "C"
