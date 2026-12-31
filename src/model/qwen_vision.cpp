#include "qwen_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <wincrypt.h>
#include <wincodec.h>
#include <wrl/client.h>
#endif

namespace ae::qwen {
#ifdef _WIN32
namespace {
using Path = std::filesystem::path;
using Microsoft::WRL::ComPtr;
using namespace std::chrono_literals;

[[noreturn]] void invalid_image() {
    throw std::invalid_argument("Expected a valid inline PNG or JPEG, up to 2 MiB, 8192 per side and 16 MP.");
}

// Check dimensions before the external tower allocates decoded RGB pixels.
std::vector<BYTE> decode(std::string_view uri) {
    constexpr std::string_view png = "data:image/png;base64,", jpeg = "data:image/jpeg;base64,";
    const bool is_png = uri.starts_with(png);
    if (!is_png && !uri.starts_with(jpeg)) invalid_image();
    uri.remove_prefix(is_png ? png.size() : jpeg.size());
    if (uri.empty() || uri.size() > 3 * 1024 * 1024) invalid_image();
    DWORD n = 0;
    auto base64 = [&](BYTE* dst) {
        return CryptStringToBinaryA(uri.data(), static_cast<DWORD>(uri.size()),
                                    CRYPT_STRING_BASE64 | CRYPT_STRING_STRICT, dst, &n, nullptr, nullptr);
    };
    if (!base64(nullptr) || !n || n > 2 * 1024 * 1024) invalid_image();
    std::vector<BYTE> bytes(n);
    if (!base64(bytes.data())) invalid_image();

    struct Apartment {
        HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Apartment() { if (SUCCEEDED(result)) CoUninitialize(); }
    } com;
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(factory.GetAddressOf()))) ||
        FAILED(factory->CreateStream(&stream)) ||
        FAILED(factory->CreateDecoder(is_png ? GUID_ContainerFormatPng : GUID_ContainerFormatJpeg,
                                      &GUID_VendorMicrosoft, &decoder)))
        throw std::runtime_error("Windows image decoder unavailable");
    UINT width = 0, height = 0;
    if (FAILED(stream->InitializeFromMemory(bytes.data(), n)) ||
        FAILED(decoder->Initialize(stream.Get(), WICDecodeMetadataCacheOnDemand)) ||
        FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&width, &height)) ||
        !width || !height || width > 8192 || height > 8192 || width * height > 16000000)
        invalid_image();
    return bytes;
}

struct WorkDir {
    Path dir;
    WorkDir() {
        GUID id;
        wchar_t name[40];
        if (FAILED(CoCreateGuid(&id)) || !StringFromGUID2(id, name, 40))
            throw std::runtime_error("cannot name vision scratch directory");
        dir = std::filesystem::temp_directory_path() / name;
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("cannot create vision scratch directory");
    }
    ~WorkDir() {
        std::error_code ec;
        for (auto name : {"request", "result"}) std::filesystem::remove(dir / name, ec);
        for (int i = 0; i < max_images; ++i) {
            std::filesystem::remove(dir / ("frame" + std::to_string(i)), ec);
            std::filesystem::remove(dir / ("rows" + std::to_string(i)), ec);
        }
        std::filesystem::remove(dir, ec);
    }
};

struct Handle {
    HANDLE value;
    explicit Handle(HANDLE h) : value(h) {
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open vision pipe");
    }
    Handle(const Handle&) = delete;
    ~Handle() { CloseHandle(value); }
};

// The child only sees its protocol handles and a minimal environment. Client
// data is never used for a command line, file name, URL fetch or search path.
bool project(const Path& exe, const Path& proj, unsigned cap, const Path& dir,
             const std::function<bool()>& cancelled) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    Handle input(CreateFileW((dir / "request").c_str(), GENERIC_READ, 0, &sa, OPEN_EXISTING, 0, nullptr));
    Handle output(CreateFileW((dir / "result").c_str(), GENERIC_WRITE, 0, &sa, CREATE_NEW, 0, nullptr));
    HANDLE inherited[]{input.value, output.value};
    STARTUPINFOEXW info{};
    info.StartupInfo.cb = sizeof(info);
    info.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    info.StartupInfo.hStdInput = input.value;
    info.StartupInfo.hStdOutput = info.StartupInfo.hStdError = output.value;
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<BYTE> storage(size);
    info.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(info.lpAttributeList, 1, 0, &size))
        throw std::runtime_error("cannot initialize vision process");
    std::unique_ptr<_PROC_THREAD_ATTRIBUTE_LIST, decltype(&DeleteProcThreadAttributeList)>
        attrs(info.lpAttributeList, DeleteProcThreadAttributeList);
    if (!UpdateProcThreadAttribute(attrs.get(), 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherited, sizeof(inherited), nullptr, nullptr))
        throw std::runtime_error("cannot configure vision process");
    auto command = L"\"" + exe.wstring() + L"\" --mmproj \"" + proj.wstring() +
                   L"\" --threads 2 --min-tokens 4 --max-tokens " + std::to_wstring(cap);
    wchar_t environment[] = L"CUDA_VISIBLE_DEVICES=-1\0HIP_VISIBLE_DEVICES=-1\0";
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                        environment, dir.c_str(), &info.StartupInfo, &pi))
        throw std::runtime_error("cannot start configured vision reader");
    Handle process(pi.hProcess), thread(pi.hThread);
    const auto deadline = std::chrono::steady_clock::now() + 120s;
    for (;;) {
        const auto status = WaitForSingleObject(process.value, 50);
        if (status == WAIT_OBJECT_0) break;
        const bool stop = cancelled && cancelled();
        if (stop || status == WAIT_FAILED || std::chrono::steady_clock::now() >= deadline) {
            TerminateProcess(process.value, 1);
            WaitForSingleObject(process.value, 5000);
            if (stop) return false;
            throw std::runtime_error("vision reader timed out");
        }
    }
    DWORD code = 0;
    if (!GetExitCodeProcess(process.value, &code) || code)
        throw std::runtime_error("vision reader failed to load the projector");
    return true;
}

std::shared_ptr<Image> read_rows(const Path& path, unsigned cap) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::invalid_argument("Vision reader rejected this image or its patch budget.");
    const auto size = in.tellg();
    in.seekg(0);
    std::uint32_t meta[5];
    if (!in.read(reinterpret_cast<char*>(meta), sizeof(meta))) invalid_image();
    const auto [magic, n, nx, ny, width] = meta;
    if (n > cap) throw std::invalid_argument("Image exceeds this server's patch budget.");
    if (magic != 0x31455653 || !n || std::uint64_t(nx) * ny != n || width != 2048 ||
        size != std::streamoff(sizeof(meta) + n * width * sizeof(float)))
        throw std::runtime_error("unexpected SVE1 image dimensions");
    auto image = std::make_shared<Image>();
    image->nx = int(nx);
    image->ny = int(ny);
    image->rows.resize(n * width);
    if (!in.read(reinterpret_cast<char*>(image->rows.data()), n * width * sizeof(float)) ||
        !std::all_of(image->rows.begin(), image->rows.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid SVE1 features");
    return image;
}
}

Projections encode_images(const Path& reader, const Path& mmproj, std::span<const std::string_view> urls,
                          unsigned max_tokens, const std::function<bool()>& cancelled) {
    if (urls.empty() || urls.size() > max_images || max_tokens < 4 * urls.size() || max_tokens > 4096)
        throw std::invalid_argument("invalid image count or token budget");
    const unsigned cap = max_tokens / unsigned(urls.size());
    WorkDir work;
    std::ofstream commands(work.dir / "request");
    for (std::size_t i = 0; i < urls.size(); ++i) {
        auto bytes = decode(urls[i]);
        std::ofstream frame(work.dir / ("frame" + std::to_string(i)), std::ios::binary);
        if (!frame.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()))
            throw std::runtime_error("cannot write vision input");
        commands << "ENC frame" << i << " rows" << i << '\n';
    }
    commands << "QUIT\n";
    commands.close();
    if (!commands) throw std::runtime_error("cannot write vision request");
    if (!project(std::filesystem::absolute(reader), std::filesystem::absolute(mmproj), cap,
                 work.dir, cancelled)) return {};
    Projections result;
    for (std::size_t i = 0; i < urls.size(); ++i)
        result.push_back(read_rows(work.dir / ("rows" + std::to_string(i)), cap));
    return result;
}
#else
Projections encode_images(const std::filesystem::path&, const std::filesystem::path&,
                          std::span<const std::string_view>, unsigned, const std::function<bool()>&) {
    throw std::invalid_argument("The SVE1 vision reader is currently available on Windows.");
}
#endif
} // namespace ae::qwen
