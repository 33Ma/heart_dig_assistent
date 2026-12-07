# 本机账号

登录页支持「密码登录」与「账号注册」。注册填写账号、密码、确认密码，成功后返回登录页并自动填入账号。

- 账号为 3–64 位，以字母或数字开头，可包含字母、数字、`.`、`_`、`-`、`@`；不区分大小写。
- 密码为 8–128 位，须同时包含字母和数字；首尾空格属于密码的一部分。
- 账号唯一；内置演示账号 `admin` 保留，不能通过注册覆盖。
- 密码使用随机 16 字节盐和 PBKDF2-HMAC-SHA256（600,000 次迭代）保存，不保存明文。

Windows 默认数据库为 `%LOCALAPPDATA%\CardioScope\accounts.sqlite3`，与程序安装目录分开；数据库文件或目录不可写时会尝试 `%APPDATA%\CardioScope`、当前用户目录下的 `CardioScopeData`，最后尝试 `%TEMP%\CardioScope\<用户名>`。缺少 `LOCALAPPDATA` 时使用当前用户的 `AppData\Local\CardioScope`。登录会检查这些位置，注册会在可写位置保存账号。可通过环境变量 `CARDIO_AUTH_DB` 指定数据库路径，相对路径会放在可写的用户数据目录中。其他环境默认保存到 `~/.cache/cardioscope/accounts.sqlite3`。

注册账号只在当前电脑使用，不提供跨设备同步、邮箱或手机号验证；找回密码入口仍为开发中提示。本机账号用于进入现有工作台，不提供不同账号之间的数据隔离。

验证：`python -m unittest tests.test_auth tests.test_login_registration -v`。测试使用隔离数据库，不写入真实账号库。
