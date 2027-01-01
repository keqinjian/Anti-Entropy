if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Studio desktop requires Windows x64 with MSVC")
endif()
enable_language(RC)
set(AE_WEBVIEW2_SDK "" CACHE PATH "Extracted Microsoft.Web.WebView2 NuGet directory (offline build)")
if(NOT AE_WEBVIEW2_SDK)
  include(FetchContent)
  FetchContent_Declare(webview2
    URL https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/1.0.3537.50/microsoft.web.webview2.1.0.3537.50.nupkg
    URL_HASH SHA256=5ea526bbd728adda0da4d31219267e96460494a427e4894c4e09d9f320f4b9aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(webview2)
  set(AE_WEBVIEW2_SDK "${webview2_SOURCE_DIR}")
endif()
set(wv "${AE_WEBVIEW2_SDK}/build/native")
add_executable(ae_desktop WIN32 apps/desktop.cpp apps/desktop.rc)
set_target_properties(ae_desktop PROPERTIES OUTPUT_NAME AntiEntropy)
target_compile_features(ae_desktop PRIVATE cxx_std_20)
target_compile_definitions(ae_desktop PRIVATE UNICODE _UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_compile_options(ae_desktop PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
target_include_directories(ae_desktop PRIVATE "${wv}/include" apps)
target_link_libraries(ae_desktop PRIVATE "${wv}/x64/WebView2LoaderStatic.lib" dwmapi shlwapi version)
add_custom_command(TARGET ae_desktop POST_BUILD COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ae_desktop>/WebView2" COMMAND ${CMAKE_COMMAND} -E copy_if_different
  "${AE_WEBVIEW2_SDK}/LICENSE.txt" "${AE_WEBVIEW2_SDK}/NOTICE.txt" "$<TARGET_FILE_DIR:ae_desktop>/WebView2/")
install(TARGETS ae_desktop RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" OPTIONAL)
install(FILES "${AE_WEBVIEW2_SDK}/LICENSE.txt" "${AE_WEBVIEW2_SDK}/NOTICE.txt"
  DESTINATION "${CMAKE_INSTALL_BINDIR}/WebView2")
