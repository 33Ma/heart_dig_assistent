# CardioAccountMgr

在 Windows 上双击 `dist\CardioAccountMgr\CardioAccountMgr.exe` 打开账号查看器。选中账号即可查看名称，点击「显示密码」可查看内置演示账号的密码。切换账号、刷新或离开窗口时，密码会自动隐藏。

查看器按 CardioScope 的账号库路径和优先级读取当前 Windows 用户的账号，支持 `CARDIO_AUTH_DB` 自定义路径。注册账号的原密码无法从加盐哈希还原。查看器以只读方式打开账号库。

## 运行源码和重新打包

在 CardioScope 项目根目录执行。源码需要 Python 3.10 或更高版本以及 PySide6，打包另需 PyInstaller。

```powershell
python -m CardioAccountMgr
.\CardioAccountMgr\build.ps1
```

可用 `-Python` 指定 Python 解释器。打包结果为 `dist\CardioAccountMgr\CardioAccountMgr.exe`。
