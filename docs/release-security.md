# 发布安全与信任边界

逆熵的 Windows ZIP 目前由维护者手工构建。本指南提供一套适配该流程的最小发布校验协议，不引入自动发布、线上签名服务或仓库密钥。**签名功能准备就绪不等于已有版本已经签名**：没有签名清单的旧版本仍不能按此协议认证。

Studio 和 `Update.cmd` 使用同一套下载校验，核对文件大小、`SHA256SUMS.txt` 及 GitHub 提供的摘要。新版更新器另检查必要启动文件，包括拆分后的 Studio 配置和计划模块；此检查不会执行新版代码，也不能替代维护者从最终 ZIP 解压后实际启动 Studio 的验收。下文的发布签名由用户手工验证。

## 贡献与发布是两条流程

- PR 的测试运行在一次性的 GitHub 托管 CPU runner 上，现有 `.github/workflows/cpu.yml` 使用 `pull_request`、只读 `contents` 权限及 `persist-credentials: false`，不需要发布权或仓库 secret。测试/构建可以执行 PR 提交的任意代码，因此成功的测试不是安全审查结果。
- 不在工作站、GPU 测试机、有私有数据或内网访问权的自托管 runner 上运行未经审阅的 PR（包括 AI 生成的 PR）。先审差异，再在隔离、无私有数据、无生产凭据的环境中验证；不要向不可信运行暴露 model、API key、签名密钥或其他敏感数据。
- 不使用 `pull_request_target` 或具有高权限的 `workflow_run` 去 checkout/执行 PR 代码或运行 PR 产物。也不将未经审阅的 PR 产物、PR 缓存或混入旧构建的文件作为正式发布包。
- 发布只从已经人工审阅、合并、固定版本标签的提交重新构建。在全新、专用的可信构建环境中使用已确认来源的工具链和固定依赖。发布凭据和签名密钥均不交给测试构建程序；签名、上传由维护者在单独的可信环境手工完成。

### 仓库维护者设置（需要手工配置）

建议在 GitHub 的设置中完成以下项目。本文档与 CODEOWNERS 本身不会启用或强制这些设置。

1. Actions 默认令牌只读；关闭 Actions 创建、批准 PR 的权限；外部贡献者的工作流执行一律需要维护者审批（即便已贡献过代码）。不要对不可信工作流发放写令牌或 secret。
2. 对 `main` 配置 ruleset/分支保护：要求 PR、必需的 CI 检查、独立的人类审阅（有第二维护者时）、新改动使旧批准失效；限制 force push 和删除。不要由自动化自行批准或合并自己的改动。单维护者也应保留逐项人工审核，不把无法满足的多人审查假装成已经完成。
3. 特别复核 `.github/**`、`Install.cmd`、`tools/**`、`CMakeLists.txt`、`cmake/**`、依赖/下载地址、解析器、原生代码与前端脚本/资源。可以配置 CODEOWNERS 交给受信任的维护者，并在 ruleset 启用 code owner review 后才构成强制约束，不能依赖 CODEOWNERS 文件自动保护。
4. 对 `v*` 版本标签限制创建者，禁止覆盖和删除；可用时启用不可变发布。旧版本发现问题，应撤回并说明、发布新版本，不在原标签下悄悄替换文件。
5. 未来若增加 release workflow，仅允许可信版本标签或显式维护者手工触发，使用专门的受保护 `release` 环境，限定受保护 tag、必要审批（有独立审阅者的情况下防止自行审批）、禁止无意绕过；权限按单个 job 最小划分。所有第三方 action 固定到其官方仓库的完整 commit SHA。测试 job 不持有发布权限，release job 绝不下载、执行 PR job 的不可信产物或共享其缓存。GitHub 环境配置及功能可用性取决于仓库设置和计划。

参考 GitHub 官方文档：[Actions 安全使用](https://docs.github.com/en/actions/reference/security/secure-use)、[工作流设置](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository)、[规则集](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository)。

## 准备签名发布（维护者）

签名清单格式 `ae.release/1` 记录仓库名、版本 tag、该 tag 的完整源码 commit、ZIP 的文件名/精确字节数/SHA-256 和构建信息说明。它是维护者对成品来源的签名声明，并不是对构建过程的硬件证明或独立复现证明。

1. 从官方仓库的已审核提交准备不可变版本标签，在一个全新 worktree/checkout 检出该 tag。核对它确实对应审核通过的精确 commit。参照 [源码构建](server.md#自行构建) 和发布验收记录，使用固定的工具链/依赖构建 Windows x64 ZIP。
2. 从明确的发布文件列表打包，不能把整个开发工作区或 `.local`、构建缓存、本机日志、模型、密钥加入 ZIP。检查其中的可执行程序、安装脚本、DLL 及其来源、许可；检查最终 ZIP 解压后能按预期运行，并完成相应验收。记录实际编译器、CUDA、CMake 版本和构建参数，不把私人路径或凭据写入记录。 若发布 CUDA 12.x 通用 GPU 包，参见 [GPU 构建验收](turing.md)，核对最终解压包中 `ae.exe` 的实际 cubin 目标（按 CUDA 版本及显式设置确定，见[架构矩阵](blackwell.md)），并将实际目标列表写入构建记录。
3. 在上述精确 tag 的干净 checkout 中，选择仓库外的发布目录（示例路径/参数需替换为实际值）。清单生成器检查当前 Git commit 与 tag 完全相同，且没有未提交/未跟踪的非忽略文件；它不会证明旧构建产物来源，也不会自动检查忽略的文件。

```powershell
$Tag = 'v0.1.0-preview.7' # 示例；替换为待发布 tag
$Asset = "D:/release/Anti-Entropy-$Tag-windows-x64.zip"
$Manifest = "D:/release/Anti-Entropy-$Tag-release.json"
python tools/release_manifest.py prepare --tag $Tag --asset $Asset --out $Manifest --build '实际 MSVC/CUDA/CMake 版本与构建参数'
if ($LASTEXITCODE -ne 0) { throw "Manifest preparation failed" }
```

4. 人工审核清单。转移最终清单/ZIP 到可信签名环境（核对转移后的 ZIP 摘要）。使用一枚专门用于发布的 OpenPGP 签名密钥，私钥保持离线或硬件保护，不提交至 Git，不放入 PR/CI/GPU 构建环境。通过独立可信渠道公示完整主密钥指纹，准备公开公钥和撤销/更换流程。此 PR 不创建、保存或配置真实密钥。在实际维护者已有签名基础设施的前提下，按以下模板单独签名：

```powershell
$Fingerprint = '<已独立确认的完整发布主密钥指纹>'
$Gpg = '<可信安装的 gpg.exe 绝对路径>'
if ($Fingerprint -notmatch '^(?:[0-9A-Fa-f]{40}|[0-9A-Fa-f]{64})$') { throw "Set the approved signing-key fingerprint" }
& $Gpg --no-options --local-user $Fingerprint --armor --detach-sign --output "$Manifest.asc" $Manifest
if ($LASTEXITCODE -ne 0) { throw "Signing failed" }
```

5. 上传经过签名确认的原始 ZIP、供 Studio 更新使用的 `SHA256SUMS.txt`、JSON 清单和独立 `.asc` 签名（以及可公开的公钥；绝不上传私钥）。签名后不要再修改清单或 ZIP。下载待发布附件并按下面的消费者命令重新验证，核对标签指向、签名指纹及成品。确认后再手工完成公开发布。

<a id="verify-release"></a>

## 运行下载的 ZIP 之前：消费者验证

需要来自可信来源的 GnuPG **2.4.6 或更新版本**（必须支持 `--assert-signer`）、Python 3.10+，以及从可信的已审阅源获取的 `tools/release_manifest.py`。不要先执行待验证的 ZIP 内的脚本，或把验证程序从它里面提取出来运行。验证应在可信的脚本目录、可信 PATH 和 GnuPG 配置/公共密钥库中执行，显式传给工具可信 GnuPG 可执行文件的绝对路径，不从 ZIP 里或下载目录找 gpg.exe。

先通过独立可信渠道确认发布者的完整签名指纹（不要只相信与 ZIP 同一份下载附件、同一个未审阅 PR 或未知网页）。将公开公钥导入本机 GnuPG 公钥库，核对完整指纹；保留此前已确认的指纹并关注撤销或更换通知。仅使用一个名字、邮箱、短 key ID 或同一下载页面给出的摘要不构成身份信任。

从已确认的发布标签查得完整 source commit，并明确选择需要验证的版本。不要从待验证的清单里反向复制“预期”的 tag、commit 或 fingerprint 值。下载 ZIP、对应 JSON 和 `.asc` 到可信目录并执行：

```powershell
# 以下变量为示例；替换为独立确认的实际值
$Tag = 'v0.1.0-preview.7'
$Commit = '<预期 tag 的完整源码 commit>'
$Fingerprint = '<独立确认的完整发布主密钥指纹>'
$Gpg = '<可信安装的 gpg.exe 绝对路径>'
$Asset = "D:/downloads/Anti-Entropy-$Tag-windows-x64.zip"
$Manifest = "D:/downloads/Anti-Entropy-$Tag-release.json"
python tools/release_manifest.py verify --gpg $Gpg --tag $Tag --commit $Commit --fingerprint $Fingerprint --asset $Asset --manifest $Manifest --signature "$Manifest.asc"
if ($LASTEXITCODE -ne 0) { throw "Do not install: verification failed" }
```

验证程序先以 GnuPG 的 `--assert-signer` 验证清单原始字节与固定指纹的签名，不自动获取或导入公钥；清单和独立签名分别限制为 16 KiB 和 64 KiB，以本次读取的内容执行验证。随后核对签过的仓库/版本/commit、文件名和字节数，再计算整个 ZIP 的 SHA-256。全部成功才退出 0，否则退出 2；不支持 `--assert-signer`、签名缺失、验证失败或内容不符都不退回仅校验摘要的方式。不要运行验证失败的包，也不要将刚验证的文件替换后再运行。

只有摘要匹配而没有可信签名，只能说明与所比较的摘要一致。签名成功也只意味着已确认的发布者对这些文件和声明签名，不能排除恶意提交、遭污染的可信构建机器/工具链、被盗私钥或未及时获得的撤销信息，更不代表模型权重或后续下载组件已被此次 ZIP 签名覆盖。

参考 GnuPG 官方 [`--assert-signer` 选项](https://www.gnupg.org/documentation/manuals/gnupg/GPG-Configuration-Options.html)。本工具调用现成密码学实现，不自定义签名算法。未来如确有可信自动发布需要，可另行采用 [GitHub artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) 绑定受保护构建工作流、源码和成品，验证时固定仓库和可信工作流身份；这不替代人工审查，也不属于当前手工签名协议。
