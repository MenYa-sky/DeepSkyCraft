# DeepSkyCraft 示例照片 · Sample images

这三张全分辨率 JPEG 随仓库提供，供开发和测试使用。可以把任一 `composite.jpg` 拖入工作台，也可以从首页右上角的 **•••** 选择对应的天体目录。

These full-resolution JPEGs are included for development and testing. Drag a photo into the workbench or open its target folder from the **•••** menu.

| 照片 · Image | 像素 · Pixels | 建议检查 · What to inspect |
| --- | ---: | --- |
| [IC 434](./ic434/composite.jpg) | 5522 × 3754 | 马头暗影与发射星云的边界 · Dark silhouette against bright emission |
| [LDN 1235](./ldn1235/composite.jpg) | 5832 × 4026 | 暗尘埃层次与亮星分离 · Faint dust and bright star separation |
| [NGC 7000](./ngc7000/composite.jpg) | 6100 × 4041 | 暗湾、亮边与横掠视差 · Parallax along the bright rim of the dark bay |

## 开发验证 · Developer check

按[中文说明](../../README.md#从源码运行)或 [English setup](../../README.en.md#run-from-source) 安装开发依赖后，在仓库根目录运行以下命令。它会对三张照片分别检查星云形态分类和自动对焦，无需下载星表。

Run this offline test from the repository root to check cloud morphology and automatic focus on all three samples.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_interstellar.py::test_real_sample_morphology_and_focus
```

## 自备素材 · Your own images

请为自己的照片新建目录，保留三个已跟踪的示例文件。新增素材默认由 Git 忽略。成品图支持 JPG、JPEG、PNG、TIF 和 TIFF。可选的无星层与恒星层应与成品图对齐。

Use a separate folder for your own images. Git ignores new sample files by default. Keep the three tracked examples intact and align optional layers with the composite.

```text
datasets/samples/
  my_target/
    composite.tif        # 成品图（必需）· Required
    starless.tif         # 无星图（可选）· Optional
    stars.tif            # 恒星图（可选）· Optional
```
