// Training only. Use the unchanged MuJoCo environment and camera. Snapshot at
// a decision boundary after observation, before writing a new motor command.
#include "../race.cpp"

static vector<Race> saved;
static vector<mjData*> buffers;
static bool valid = false;

API int stash_batch() {
    if (!model || samples || races.empty()) return -1;
    if (buffers.empty()) {
        buffers.resize(races.size(),nullptr);
        for (auto &p : buffers) p=mj_makeData(model);
    }
    if (buffers.size()!=races.size()) return -2;
    saved=races;
    for (size_t j=0;j<races.size();j++) {
        if (!buffers[j]) return -3;
        saved[j].d=mj_copyData(buffers[j],model,races[j].d);
    }
    valid=true;
    return int(races.size());
}
API int restore_batch() {
    if (!valid || samples || saved.size()!=races.size()) return -1;
    for (size_t j=0;j<races.size();j++) {
        auto *d=races[j].d;
        races[j]=saved[j];
        races[j].d=mj_copyData(d,model,saved[j].d);
    }
    return int(races.size());
}
API void free_stash() {
    for (auto p: buffers) if (p) mj_deleteData(p);
    saved.clear();buffers.clear();valid=false;
}
