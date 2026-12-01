#ifndef DASPR_FFI_H
#define DASPR_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DasprRotLib DasprRotLib;

typedef struct {
    char chain_id;
    int32_t seq_id;
    char target_aa_case;
    double n[3];
    double ca[3];
    double c[3];
    double o[3];
} DasprBackboneRes;

typedef struct {
    char chain_id;
    int32_t seq_id;
    char res_name[4];
    char atom_name[5];
    char element[3];
    double pos[3];
} DasprPackedAtom;

typedef struct {
    DasprPackedAtom* atoms;
    size_t count;
} DasprPackedResult;

DasprRotLib* daspr_rotlib_load(const char* rotlib_path, char* err_buf, size_t err_cap);
void daspr_rotlib_free(DasprRotLib* lib);

int32_t daspr_pack_memory(
    const DasprRotLib* lib,
    const DasprBackboneRes* residues,
    size_t n_res,
    DasprPackedResult* out,
    char* err_buf,
    size_t err_cap
);

void daspr_result_free(DasprPackedResult* res);

#ifdef __cplusplus
}
#endif

#endif
