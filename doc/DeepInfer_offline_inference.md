# V4 离线推理 核心伪代码

## 入口
```
main():
    ep, dp, cp = parse_args()
    world_size = dp * cp
    launch_dp(worker, dp)          // 起 dp 个子进程
```

## 每个子进程
```
worker(dp_size, dp_rank):
    eplb = !disable_eplb

    setup_env(eplb)                // 写环境变量

    if hardware() == "nvidia":
        setenv BATCH_INVARIANT

    llm = create_llm(model, dp_rank, ep, cp)

    prompts = prepare(dp_rank)
    if long_context:
        token_ids = pad_to_16k(prompts)

    outputs = llm.generate(prompts, token_ids)

    for o in outputs:
        print(decode(o), ppl(o), accept_rate(o))

    llm.close()
```

## create_llm
```
create_llm(model, rank, ep, cp):
    setenv(extra_env)
    path = resolve(model)          // 本地 → 否则 HF 下载
    set CUDA_VISIBLE_DEVICES       // rank/cp 算可见卡
    import torch                   // 必须在设完设备之后
    import LLM                     // lazy import deepinfer
    return LLM(path, ep, cp, rank)
```
