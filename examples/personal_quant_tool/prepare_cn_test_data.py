import json
from pathlib import Path

from qlib import init
from qlib.constant import REG_CN
from qlib.data import D


def main() -> None:
    init(provider_uri="C:/Users/Administrator/.qlib/qlib_data/cn_data", region=REG_CN)
    instruments = D.instruments("csi300")
    symbols = D.list_instruments(
        instruments, start_time="2018-01-01", end_time="2024-12-31", as_list=True
    )[:30]
    data = D.features(
        symbols, ["$close"], start_time="2018-01-01", end_time="2024-12-31", freq="day"
    )
    out_dir = Path("d:/My_Cursor_Project/qlib/examples/personal_quant_tool/cn_csv_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = data.reset_index().rename(columns={"instrument": "symbol", "$close": "close"})
    for symbol, group in frame.groupby("symbol"):
        group[["datetime", "close"]].rename(columns={"datetime": "date"}).to_csv(
            out_dir / f"{symbol}.csv", index=False
        )

    cfg = json.loads(
        Path("d:/My_Cursor_Project/qlib/examples/personal_quant_tool/config.example.json").read_text(
            encoding="utf-8"
        )
    )
    cfg["benchmark"] = symbols[0]
    cfg["walkforward"] = {"train_years": 3, "test_years": 1, "step_years": 1}
    cfg["max_assets"] = 8
    out_cfg = Path("d:/My_Cursor_Project/qlib/examples/personal_quant_tool/config.cn.test.json")
    out_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"exported_symbols={len(symbols)}")
    print(f"benchmark={symbols[0]}")
    print(f"data_dir={out_dir}")
    print(f"config_path={out_cfg}")


if __name__ == "__main__":
    main()
