#pragma once

#include "core/binary_file.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ae {
// Read-only subrange of an existing weight file. Map only the selected tensor,
// including the alignment prefix required by the host.
class ReadView {
    const void* base_{};
    size_t prefix_{}, length_{};
public:
    static size_t alignment() {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwAllocationGranularity;
#else
        return size_t(sysconf(_SC_PAGESIZE));
#endif
    }
    // Reuse the section across disjoint windows. Only a live ReadView
    // maps address space. The source owns no pages.
    class Source {
        friend class ReadView;
#ifdef _WIN32
        HANDLE map_{};
#else
        int fd_;
#endif
    public:
        explicit Source(const BinaryFile& file) {
#ifdef _WIN32
            auto handle=reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(file.fp_)));
            map_=CreateFileMappingW(handle,nullptr,PAGE_READONLY,0,0,nullptr);
            if (!map_) throw std::runtime_error("cannot map weight file");
#else
            fd_=fileno(file.fp_);
#endif
        }
        Source(const Source&)=delete;
        ~Source() {
#ifdef _WIN32
            CloseHandle(map_);
#endif
        }
    };

    ReadView(const BinaryFile& file, uint64_t offset, size_t bytes):ReadView(Source(file),offset,bytes) {}
    ReadView(const Source& source, uint64_t offset, size_t bytes) {
        prefix_=offset%alignment();
        length_=prefix_+bytes;
        const uint64_t first=offset-prefix_;
#ifdef _WIN32
        base_=MapViewOfFile(source.map_,FILE_MAP_READ,DWORD(first>>32),DWORD(first),length_);
        if (!base_) throw std::runtime_error("cannot map weight range");
#else
        base_=mmap(nullptr,length_,PROT_READ,MAP_PRIVATE,source.fd_,first);
        if (base_==MAP_FAILED) throw std::runtime_error("cannot map weight range");
#endif
    }
    ReadView(const ReadView&)=delete;
#ifdef __linux__
    void random_access() const { madvise(const_cast<void*>(base_),length_,MADV_RANDOM); }
#endif
    ~ReadView() {
#ifdef _WIN32
        UnmapViewOfFile(base_);
#else
        munmap(const_cast<void*>(base_),length_);
#endif
    }
    const std::byte* data() const { return static_cast<const std::byte*>(base_)+prefix_; }
};
}
