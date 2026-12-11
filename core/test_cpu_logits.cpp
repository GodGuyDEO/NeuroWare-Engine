// CPU-only logits (make_cpu_device) — for the --cpu build target.
// usage: nw-test-cpu-logits <model.gguf> <ctx> <tok> [tok...]
// prints CPU logits to stdout (compare to llama); stderr has load/forward errors.
#include "forward.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
int main(int argc, char** argv){
    if(argc<4){ fprintf(stderr,"usage: %s <model.gguf> <ctx> <tok>...\n",argv[0]); return 2; }
    nw::Gguf g; std::string err;
    if(!g.load(argv[1],err)){ fprintf(stderr,"gguf load: %s\n",err.c_str()); return 2; }
    int ctx=atoi(argv[2]); std::vector<int> tok;
    for(int i=3;i<argc;i++) tok.push_back(atoi(argv[i]));
    auto cpu = nw::make_cpu_device();
    nw::Forward fc(*cpu, g);
    if(!fc.load(ctx,err)){ fprintf(stderr,"cpu load: %s\n",err.c_str()); return 2; }
    std::vector<float> lc;
    if(!fc.forward(tok,lc,err)){ fprintf(stderr,"cpu fwd: %s\n",err.c_str()); return 2; }
    for(float v:lc) printf("%.9g\n",v);
    return 0;
}
