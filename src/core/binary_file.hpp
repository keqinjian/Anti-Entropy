#pragma once
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

namespace ae {
// Explicit offsets and unbuffered transfers keep tiny sparse rows and multi-MiB
// weight loads independent of the standard stream buffer size. OS cache stays on.
class BinaryFile {
    friend class ReadView;
    std::FILE* fp_{};
    uint64_t pos_=0;
    bool positioned_=true;
public:
    explicit BinaryFile(const std::filesystem::path& path) {
#ifdef _WIN32
        _wfopen_s(&fp_,path.c_str(),L"rb");
#else
        fp_=std::fopen(path.c_str(),"rb");
#endif
        if (!fp_) throw std::runtime_error("cannot open weight file");
        std::setvbuf(fp_,nullptr,_IONBF,0);
    }
    BinaryFile(const BinaryFile&) = delete;
    ~BinaryFile() { std::fclose(fp_); }

    void read(uint64_t offset,void* dst,size_t bytes) {
        if (!positioned_ || pos_!=offset) {
            if (!positioned_) std::clearerr(fp_);
#ifdef _WIN32
            int status=_fseeki64(fp_,offset,SEEK_SET);
#else
            int status=fseeko(fp_,offset,SEEK_SET);
#endif
            if (status) {
                positioned_=false;
                throw std::runtime_error("weight seek failed");
            }
        }
        if (std::fread(dst,1,bytes,fp_)!=bytes) {
            // A partial read advances the underlying cursor and can set EOF.
            // The next request must clear the error and seek even at pos_.
            positioned_=false;
            throw std::runtime_error("short weight read");
        }
        pos_=offset+bytes;
        positioned_=true;
    }
};
}
