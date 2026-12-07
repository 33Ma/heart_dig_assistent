# CardioScope Windows 打包

项目使用 `CardioScope.spec` 动态收集业务模块、PySide6、PyVista/VTK、SimpleITK、算法数据和内置知识库资源。

在项目目录执行：

```powershell
.\build.ps1 -Clean
```

默认生成更稳定的目录版：

```text
dist\CardioScope\CardioScope.exe
```

如需单文件版本：

```powershell
.\build.ps1 -Mode onefile -Clean
```

首次环境没有 PyInstaller 时，可以显式安装依赖：

```powershell
.\build.ps1 -InstallMissing
```

`-IncludeDemoDicom` 可将小型合成 DICOM 示例一并放入包内。标准 DICOM 数据集、训练语料、本地大模型和 `llama.cpp` 服务不会被默认打进应用：它们体积较大或属于外部运行时，应用仍可通过设置页连接本地 `llama.cpp` API，以及通过“打开 DICOM”选择外部影像目录。

发布前建议在一台未安装开发依赖的 Windows 机器上启动 `CardioScope.exe`，并分别验证数据导入、模型分析、内置知识库检索和三维心脏页面。
