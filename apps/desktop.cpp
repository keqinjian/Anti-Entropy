// Studio's local API owns the model. Only the window and its private child share the pipes.
#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <wrl.h>
#include <WebView2.h>
#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
using std::wstring;
namespace fs = std::filesystem;

constexpr wchar_t title[] = L"Anti-Entropy";
constexpr UINT tray_msg = WM_APP + 1;
const UINT taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");
HWND window;
NOTIFYICONDATAW tray{sizeof(tray)};
ComPtr<ICoreWebView2Controller> controller;
ComPtr<ICoreWebView2> web;
HANDLE service, commands, replies;
fs::path profile;
std::string pending;
wstring entry, origin;
bool closing, reused, background, browser;
COLORREF night = RGB(14, 18, 27);

void alert(const wchar_t* message) {
    MessageBoxW(IsWindowVisible(window) ? window : nullptr, message, title,
                MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND);
}

// The only arguments passed to Python are file paths. No shell evaluation.
wstring quote(const fs::path& path) {
    auto s = path.wstring();
    if (s.ends_with(L'\\')) s += L'\\';
    return L"\"" + s + L"\"";
}

bool start_service() {
    wchar_t module[32768]{};
    GetModuleFileNameW(nullptr, module, ARRAYSIZE(module));
    auto bin = fs::path(module).parent_path();
    auto root = bin;
    if (fs::is_regular_file(bin.parent_path() / L"share/doc/AntiEntropy/tools/studio_server.py"))
        root = bin.parent_path() / L"share/doc/AntiEntropy";
    else
        for (int n = 0; n < 3 && !fs::exists(root / "tools/studio_server.py"); ++n)
            root = root.parent_path();
    const auto script = root / "tools/studio_server.py";
    fs::path engine = bin / "ae.exe", python, state;
    PWSTR local{};
    if (FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &local))) return false;
    state = fs::path(local) / L"AntiEntropy/Studio";
    CoTaskMemFree(local);
    int argc{};
    auto argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    for (int i = 1; i < argc; ++i) {
        std::wstring_view flag(argv[i]);
        if (flag == L"--all-gpus") {
            SetEnvironmentVariableW(L"CUDA_VISIBLE_DEVICES", nullptr);
            continue;
        }
        if (i + 1 == argc) break;
        auto path = fs::absolute(argv[++i]);
        if (flag == L"--python") python = path;
        if (flag == L"--ae") engine = path;
        if (flag == L"--state") state = path;
    }
    LocalFree(argv);
    if (python.empty()) {
        const auto tools = root / ".local/tools";
        if (fs::is_directory(tools))
            for (auto& dir : fs::directory_iterator(tools))
                if (dir.path().filename().wstring().starts_with(L"python-") &&
                    fs::is_regular_file(dir.path() / "python.exe")) python = dir.path() / "python.exe";
        if (python.empty() && _wgetenv(L"PATH")) {
            std::wistringstream paths(_wgetenv(L"PATH"));
            for (wstring dir; std::getline(paths, dir, L';');) {
                std::erase(dir, L'"');
                const auto file = fs::path(dir) / L"python.exe";
                if (!file.is_absolute() || !_wcsicmp(file.parent_path().filename().c_str(), L"WindowsApps"))
                    continue;
                std::error_code ec;
                if (fs::is_regular_file(file, ec)) {
                    python = file;
                    break;
                }
            }
        }
    }
    if (!fs::is_regular_file(script) || !fs::is_regular_file(engine) || !fs::is_regular_file(python))
        return false;
    profile = state / "WebView2";
    wstring cmd = quote(python) + L" -X utf8 -B -u " + quote(script) + L" --desktop --ae " +
                  quote(engine) + L" --state " + quote(state);
    if (auto cuda = _wgetenv(L"CUDA_PATH"); cuda && _wgetenv(L"PATH")) {
        wstring prefix = wstring(cuda) + L"\\bin";
        SetEnvironmentVariableW(L"PATH", (prefix + L";" + prefix + L"\\x64;" + _wgetenv(L"PATH")).c_str());
    }
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    STARTUPINFOW si{sizeof(si)};
    si.dwFlags = STARTF_USESTDHANDLES;
    PROCESS_INFORMATION pi{};
    if (!CreatePipe(&si.hStdInput, &commands, &sa, 0) || !CreatePipe(&replies, &si.hStdOutput, &sa, 0))
        return false;
    SetHandleInformation(commands, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(replies, HANDLE_FLAG_INHERIT, 0);
    si.hStdError = si.hStdOutput;
    auto started = CreateProcessW(python.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                  nullptr, root.c_str(), &si, &pi);
    CloseHandle(si.hStdInput);
    CloseHandle(si.hStdOutput);
    if (!started) return false;
    CloseHandle(pi.hThread);
    service = pi.hProcess;
    return true;
}

void send(std::string_view line) {
    DWORD n{};
    WriteFile(commands, line.data(), DWORD(line.size()), &n, nullptr);
}

void show() {
    background = false;
    ShowWindow(window, IsIconic(window) ? SW_RESTORE : SW_SHOW);
    SetForegroundWindow(window);
    if (controller) controller->put_IsVisible(TRUE);
}

void minimize_to_tray() {
    if (!Shell_NotifyIconW(NIM_MODIFY, &tray) && !Shell_NotifyIconW(NIM_ADD, &tray)) {
        ShowWindow(window, SW_MINIMIZE);
        return;
    }
    background = true;
    ShowWindow(window, SW_HIDE);
    if (controller) controller->put_IsVisible(FALSE);
}

void fallback() {
    if (browser) return;
    browser = true;
    show();
    alert(L"桌面视图未能启动，将用默认浏览器打开工作台。\n可安装或修复 Microsoft Edge WebView2 Runtime 后重试。");
    send("browser\n");
    minimize_to_tray();
}

void resize() {
    if (!controller) return;
    if (background || IsIconic(window)) {
        controller->put_IsVisible(FALSE);
        return;
    }
    controller->put_IsVisible(TRUE);
    RECT rect{};
    GetClientRect(window, &rect);
    controller->put_Bounds(rect);
}

void external(const wchar_t* uri, BOOL gesture) {
    if (gesture && uri && std::wstring_view(uri).starts_with(L"https://"))
        ShellExecuteW(window, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
}

HRESULT ready(HRESULT result, ICoreWebView2Controller* view) {
    if (FAILED(result) || !view || FAILED(view->get_CoreWebView2(&web))) {
        fallback();
        return S_OK;
    }
    controller = view;
    ComPtr<ICoreWebView2Controller2> colors;
    if (SUCCEEDED(controller.As(&colors))) colors->put_DefaultBackgroundColor({255, 14, 18, 27});
    ComPtr<ICoreWebView2Settings> settings;
    if (SUCCEEDED(web->get_Settings(&settings))) {
        settings->put_AreHostObjectsAllowed(FALSE);
        settings->put_IsWebMessageEnabled(FALSE);
        settings->put_IsStatusBarEnabled(FALSE);
    }
    EventRegistrationToken token{};
    web->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
        [](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) -> HRESULT {
            PWSTR url{};
            BOOL gesture{};
            args->get_Uri(&url);
            if (!url || !std::wstring_view(url).starts_with(origin)) {
                args->put_Cancel(TRUE);
                args->get_IsUserInitiated(&gesture);
                external(url, gesture);
            }
            CoTaskMemFree(url);
            return S_OK;
        }).Get(), &token);
    web->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [](ICoreWebView2* sender, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
            args->put_Handled(TRUE);
            PWSTR url{};
            BOOL gesture{};
            args->get_Uri(&url);
            args->get_IsUserInitiated(&gesture);
            if (gesture && url && std::wstring_view(url).starts_with(origin)) sender->Navigate(url);
            else external(url, gesture);
            CoTaskMemFree(url);
            return S_OK;
        }).Get(), &token);
    web->add_WindowCloseRequested(Callback<ICoreWebView2WindowCloseRequestedEventHandler>(
        [](ICoreWebView2*, IUnknown*) -> HRESULT { PostMessageW(window, WM_CLOSE, 0, 0); return S_OK; }
    ).Get(), &token);
    resize();
    if (FAILED(web->Navigate(entry.c_str()))) fallback();
    return S_OK;
}

void open_view() {
    auto callback = Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [](HRESULT result, ICoreWebView2Environment* env) -> HRESULT {
            if (FAILED(result) || !env || FAILED(env->CreateCoreWebView2Controller(window,
                    Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(ready).Get())))
                fallback();
            return S_OK;
        });
    if (FAILED(CreateCoreWebView2EnvironmentWithOptions(nullptr, profile.c_str(), nullptr, callback.Get())))
        fallback();
}

void command(UINT id) {
    if (id == 1) {
        if (browser) send("browser\n"); else show();
    } else if (id == 2) {
        send("browser\n");
    } else if (id == 3 && !closing) {
        send("exit\n");
        closing = true;
    } else if (id == 4) {
        minimize_to_tray();
    }
}

void menu() {
    HMENU popup = CreatePopupMenu();
    AppendMenuW(popup, MF_STRING, 1, L"打开逆熵 Studio");
    if (!browser) AppendMenuW(popup, MF_STRING, 2, L"在浏览器中打开");
    AppendMenuW(popup, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(popup, MF_STRING, 3, L"退出 Studio");
    SetMenuDefaultItem(popup, 1, FALSE);
    POINT mouse;
    GetCursorPos(&mouse);
    SetForegroundWindow(window);
    UINT id = TrackPopupMenu(popup, TPM_RETURNCMD | TPM_RIGHTBUTTON, mouse.x, mouse.y, 0, window, nullptr);
    DestroyMenu(popup);
    PostMessageW(window, WM_NULL, 0, 0);
    command(id);
}

void dispatch(const std::string& line) {
    if (line.starts_with("STATUS ")) {
        auto state = line == "STATUS SERVING" ? L"本机服务已启动" :
                     line == "STATUS WORK" ? L"正在执行任务" :
                     line == "STATUS DOWNLOAD" ? L"正在下载权重" : L"待命";
        swprintf_s(tray.szTip, L"逆熵 Studio  ·  %s", state);
        Shell_NotifyIconW(NIM_MODIFY, &tray);
    }
    if (line == "REUSED") reused = true;
    if (line == "FOCUS") command(1);
    if (line == "TRAY") {
        closing = false;
        minimize_to_tray();
        auto info = tray;
        info.uFlags = NIF_INFO;
        wcscpy_s(info.szInfoTitle, L"逆熵 Studio 正在后台运行");
        wcscpy_s(info.szInfo, L"服务和任务已保留。双击托盘图标或桌面快捷方式即可返回。");
        Shell_NotifyIconW(NIM_MODIFY, &info);
    }
    if (line == "BUSY") {
        closing = false;
        show();
        alert(L"仍有服务或任务在运行。请先停止服务、暂停下载或等待任务完成，再退出。");
    }
    if (line == "NO_BROWSER") {
        show();
        alert(L"无法打开默认浏览器。请检查 Windows 默认应用设置。");
    }
    if (entry.empty() && line.starts_with("READY http://127.0.0.1:")) {
        entry.assign(line.begin() + 6, line.end());
        auto path = entry.find(L"/open/");
        if (path == wstring::npos) return;
        origin = entry.substr(0, path + 1);
        Shell_NotifyIconW(NIM_ADD, &tray);
        SetTimer(window, 1, 400, nullptr);
        open_view();
    }
}

void poll() {
    DWORD n{};
    char data[4096];
    while (PeekNamedPipe(replies, nullptr, 0, nullptr, &n, nullptr) && n) {
        if (!ReadFile(replies, data, std::min<DWORD>(n, sizeof(data)), &n, nullptr)) break;
        pending.append(data, n);
        for (;;) {
            auto end = pending.find('\n');
            if (end == std::string::npos) break;
            auto line = pending.substr(0, end);
            pending.erase(0, end + 1);
            if (line.ends_with('\r')) line.pop_back();
            dispatch(line);
        }
    }
    if (WaitForSingleObject(service, 0) == WAIT_OBJECT_0) {
        KillTimer(window, 1);
        DWORD code{};
        GetExitCodeProcess(service, &code);
        if (!reused && (code || entry.empty()))
            alert(L"本机服务未能正常运行。\n请在安装目录执行 Install.cmd -NoOpen 查看诊断信息。");
        DestroyWindow(window);
    }
}

LRESULT CALLBACK handle(HWND hwnd, UINT msg, WPARAM w, LPARAM l) {
    if (msg == taskbar_created && !entry.empty()) Shell_NotifyIconW(NIM_ADD, &tray);
    switch (msg) {
    case WM_TIMER:
        if (w == 2) {
            KillTimer(hwnd, 2);
            if (!reused && !background) ShowWindow(hwnd, SW_SHOW);
        } else poll();
        return 0;
    case WM_SIZE: resize(); return 0;
    case WM_MOVE: if (controller) controller->NotifyParentWindowPositionChanged(); break;
    case WM_SETFOCUS:
        if (controller) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        break;
    case WM_GETMINMAXINFO:
        reinterpret_cast<MINMAXINFO*>(l)->ptMinTrackSize = {560, 440};
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT paint{};
        HDC dc = BeginPaint(hwnd, &paint);
        RECT box{};
        GetClientRect(hwnd, &box);
        SetDCBrushColor(dc, night);
        FillRect(dc, &box, HBRUSH(GetStockObject(DC_BRUSH)));
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(105, 214, 255));
        SelectObject(dc, GetStockObject(DEFAULT_GUI_FONT));
        DrawTextW(dc, browser ? L"Studio 已切换到浏览器" : L"ANTI-ENTROPY    /    STUDIO      ·      正在连接本机引擎",
                  -1, &box, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        EndPaint(hwnd, &paint);
        return 0;
    }
    case tray_msg:
        if (l == WM_LBUTTONUP || l == NIN_BALLOONUSERCLICK || l == NIN_KEYSELECT) command(1);
        if (l == WM_RBUTTONUP) menu();
        return 0;
    case WM_SYSCOMMAND:
        if (w == 1001 && !entry.empty()) { command(2); return 0; }
        if (w == 1002 && !entry.empty()) { command(4); return 0; }
        break;
    case WM_CLOSE:
        if (!closing) {
            closing = true;
            send("close\n");
        }
        return 0;
    case WM_DESTROY:
        Shell_NotifyIconW(NIM_DELETE, &tray);
        if (controller) controller->Close();
        web.Reset();
        controller.Reset();
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, w, l);
}
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) return 1;
    WNDCLASSW cls{};
    cls.hInstance = instance;
    cls.lpszClassName = L"AntiEntropy.Studio";
    cls.lpfnWndProc = handle;
    cls.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(101));
    cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassW(&cls);
    RECT space{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &space, 0);
    int width = std::min(MulDiv(1420, GetDpiForSystem(), 96), int((space.right - space.left) * .94));
    int height = std::min(MulDiv(914, GetDpiForSystem(), 96), int((space.bottom - space.top) * .94));
    window = CreateWindowExW(0, cls.lpszClassName, title, WS_OVERLAPPEDWINDOW,
        (space.right + space.left - width)/2, (space.bottom + space.top - height)/2, width, height,
        nullptr, nullptr, instance, nullptr);
    if (!window) return 1;
    BOOL dark = TRUE;
    DwmSetWindowAttribute(window, 20, &dark, sizeof(dark));
    auto system = GetSystemMenu(window, FALSE);
    AppendMenuW(system, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(system, MF_STRING, 1001, L"在浏览器中打开");
    AppendMenuW(system, MF_STRING, 1002, L"最小化到托盘");
    tray.hWnd = window;
    tray.uID = 1;
    tray.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    tray.uCallbackMessage = tray_msg;
    tray.hIcon = cls.hIcon;
    wcscpy_s(tray.szTip, title);
    try {
        if (!start_service()) throw std::runtime_error("startup");
    } catch (const std::exception&) {
        alert(L"无法启动桌面版。请完整解压，在安装目录双击 Install.cmd 准备引擎和 Python。");
        return 1;
    }
    SetTimer(window, 1, 80, nullptr);
    // Skip the startup flash when the existing instance takes the focus request.
    SetTimer(window, 2, 450, nullptr);
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    CloseHandle(commands);
    CloseHandle(replies);
    CloseHandle(service);
    CoUninitialize();
    return 0;
}
