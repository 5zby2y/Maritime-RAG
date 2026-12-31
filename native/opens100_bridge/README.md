# OpenS100-skia 无头桥接 CLI (`opens100_bridge`)

基于 `D:\OpenS100-skia`（`opens100::dataset` + `opens100::coverage`）的无窗口 C++20 命令行桥接程序，用于将 IHO S-101（ISO 8211 `.000`）海图要素与属性无损导出为 WGS84 GeoJSON 供 `Maritime-RAG` 的 `ChartRepository` / `/mcp/chart/` 服务直接建立空间索引。

## 重新编译（Windows + VS 2026 + Ninja）

```powershell
cmd.exe /c 'call "E:\Visual Studio\VC\Auxiliary\Build\vcvars64.bat" && "E:\Visual Studio\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -S "e:\pythonCode\Maritime-RAG\native\opens100_bridge" -B "e:\pythonCode\Maritime-RAG\native\opens100_bridge\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="D:/OpenS100/vcpkg_installed/x64-windows/x64-windows" -DOPENS100_SOURCE_DIR="D:/OpenS100-skia" -DOPENS100_RUNTIME_BIN_DIR="D:/OpenS100/vcpkg_installed/x64-windows/x64-windows/bin" && "E:\Visual Studio\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build "e:\pythonCode\Maritime-RAG\native\opens100_bridge\build" -j'
```

## 用法

```powershell
# 导出 S-101 图幅（输出路径为 "-" 时直出 UTF-8 GeoJSON 到 stdout）
.\native\opens100_bridge\build\opens100_bridge.exe export-s101 D:\Maritime-RAG\chart\fc\S-101_FC.xml D:\Maritime-RAG\chart\s101\101CN0044125.000 out.geojson

# 检查 S-102 HDF5 元数据
.\native\opens100_bridge\build\opens100_bridge.exe inspect-s102 D:\Maritime-RAG\chart\s102\1021C0044125.H5

# 通过 Maritime-RAG CLI 一键增量构建全部 S-101 缓存并检查目录
.\.venv\Scripts\python.exe -m backends.app.cli chart --build --info
```
