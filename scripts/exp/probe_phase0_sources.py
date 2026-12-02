#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段0 市场级数据源探针 —— 已废弃（2026-12-02）。

原实现依赖 akshare 探测北向资金/两融/期指升贴水/宏观利率四类数据源。
随 akshare 依赖整体移除（交易日历已改从本地 index_daily 读取），本探针
不再有可用依赖，且 phase0 结论已归档于 TRAINING_ITERATIONS.detail.md。

历史结论摘要（供查证，勿据此重新启用 akshare）：
  - 北向资金日度净流入自 2024-08-19 停披露，已剔除；
  - 两融/期指/SHIBOR/LPR/国债 5 类源在 2026-08 实测可达；
  - 市场级列在加性 NAM 里零横截面判别力，生产 T147 未启用 mkt_*。

如需重新验证上游数据，请用独立的 akshare 环境（F:/Anaconda/python.exe），
不要在本项目恢复 akshare 依赖。
"""
import sys


def main() -> int:
    print('本探针已废弃：akshare 依赖已移除，phase0 结论已归档。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
