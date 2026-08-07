<style type="text/css">
    h1 { counter-reset: h2counter; }
    h2 { counter-reset: h3counter; }
    h3 { counter-reset: h4counter; }
    h4 { counter-reset: h5counter; }
    h5 { counter-reset: h6counter; }
    h6 { }
    h2:before {
      counter-increment: h2counter;
      content: counter(h2counter) ".\0000a0\0000a0";
    }
    h3:before {
      counter-increment: h3counter;
      content: counter(h2counter) "."
                counter(h3counter) ".\0000a0\0000a0";
    }
    h4:before {
      counter-increment: h4counter;
      content: counter(h2counter) "."
                counter(h3counter) "."
                counter(h4counter) ".\0000a0\0000a0";
    }
    h5:before {
      counter-increment: h5counter;
      content: counter(h2counter) "."
                counter(h3counter) "."
                counter(h4counter) "."
                counter(h5counter) ".\0000a0\0000a0";
    }
    h6:before {
      counter-increment: h6counter;
      content: counter(h2counter) "."
                counter(h3counter) "."
                counter(h4counter) "."
                counter(h5counter) "."
                counter(h6counter) ".\0000a0\0000a0";
    }
</style>

# 九格新一代8B-V2大模型使用文档

本文档介绍九格新一代大模型8B-V2版本的推理方式。九格模型可以在英伟达显卡以及昇腾、沐曦、天数、昆仑芯等国产显卡上进行推理。下文将分别介绍英伟达显卡和国产显卡上的推理方法。

## 目录

<!-- - [仓库目录结构](#仓库目录结构) -->

- [目录](#目录)
- [模型下载](#模型下载)
- [推理方法](#推理方法)
    - [英伟达显卡上的推理](#英伟达显卡上的推理)
    - [国产显卡上的推理](#国产显卡上的推理)
        

## 模型下载

可在 https://thunlp-model.oss-cn-wulanchabu.aliyuncs.com/9g_8b_v2_thinking.tar 下载8B模型。模型下载完成后，可通过`tar -xzvf 9g_8b_v2_thinking.tar`命令进行解压。

## 推理方法

### 英伟达显卡上的推理

目前，在英伟达显卡上，九格模型支持四种推理方法：

1. 使用原生huggingface transformer的`generate`函数进行推理；
2. 使用性能更好的 vllm 框架进行推理；
3. 使用vllm将模型部署为服务，可使用OpenAI API发送请求来进行推理；
4. 编译九源智能计算架构 InfiniCore 和九源推理引擎 InfiniLM 并将模型部署为服务，使用OpenAI API发送请求来进行推理。

推理代码示例可参见后文说明。完成模型下载并依照步骤安装所需的各项依赖后，即可使用全部的三种推理方式。

#### Transformers/VLLM推理环境配置

完成模型下载后，需要安装英伟达显卡所需的各项依赖。环境配置步骤分为Conda环境安装、Pytorch安装、其余依赖项安装三步。

**conda 环境安装**

首先需要创建conda环境，推荐Python版本为python 3.10.16。

```shell
conda create -n fm-9g python=3.10.16
```

之后，激活创建的环境：

```shell
conda activate fm-9g
```

**Pytorch安装**

推荐使用Pytorch 2.7.1版本，此版本与我们预编译的vllm whl文件匹配。可在[此链接处](https://download.pytorch.org/whl/cu126/torch-2.7.1%2Bcu126-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=03b83a0f2c1e90afafd7a5728b956e211bb3e6c56ea3d7d8c7638a659e448d5f)下载对应版本的Pytorch安装包，也可以通过

```shell
conda install pytorch==2.7.1
```
命令进行安装。

**安装其他依赖包**

```shell
pip install transformers==4.55.2
pip install datamodel-code-generator
pip install accelerate
pip install jsonschema
pip install pytrie
pip install sentencepiece
pip install protobuf
```

**安装vllm依赖**

使用vllm进行推理可使用我们预编译的vllm whl安装包，也可安装官方的vllm 0.10.1版本，通过补丁包添加九格模型的支持。

预编译的vllm whl安装包在CUDA12.2、python3.10环境下编译，适配预编译版本为cuda 12.x的torch 2.7.1，可安装后执行推理。安装包可在 [https://drive.weixin.qq.com/s?k=AKIAqQfNADgZzZrwXj](https://drive.weixin.qq.com/s?k=AKIAqQfNADgZzZrwXj) 下载。此版本的Vllm安装包适用于FM9G 8B V2模型。可执行以下命令进行安装：

```shell
pip install vllm-0.1.dev3+ge5ad5b7.d20250912.cu121-cp310-cp310-linux_x86_64.whl
```

补丁包可在[此链接](https://drive.weixin.qq.com/s?k=AKIAqQfNADglezDM0I)下载。在完成官方的vllm 0.10.1版本安装后，执行

```shell
pip install vllm_9g_plugins-0.10.1-py3-none-any.whl
```
即可安装vllm补丁包，完成对九格模型的兼容。补丁包安装适用于硬件环境与预编译vllm安装包不一致的场景，如果遇到预编译vllm安装包安装失败、安装后解码失败、安装后解码产生乱码等问题，可以尝试卸载预编译包，安装官方vllm 0.10.1版本及补丁包。


#### Transformers/VLLM推理脚本示例

##### transformers原生代码推理脚本示例

此代码适用于8B模型单卡推理。在指定路径时，需指定pytorch_model.bin文件**所在目录**的路径，注意不是pytorch_model.bin文件本身的路径。

```python
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

if __name__ == "__main__":
    model_path = "XXXX"  # 请替换为你的pytorch_model.bin文件所在的目录的路径
    prompt = "山东最高的山是？"

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True
    )
    model.to(device)
    model.eval()

    prompt = tokenizer.apply_chat_template(conversation=[{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=True) # 设定为True可打开深思考模式，否则关闭深思考模式

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.to(model.device)
    with torch.no_grad():
        res = model.generate(**inputs, max_new_tokens=256)
    responses = tokenizer.decode(res[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    ai_answer = responses.strip()
    print(ai_answer)
```

##### vllm离线批量推理脚本示例

此脚本适用于8B模型vllm离线推理。同样，在指定路径时，需指定pytorch_model.bin文件**所在目录**的路径。

```python
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

if __name__ == '__main__':

    # 提示用例，定义了一个包含多个问题的列表，这些问题将被用于生成回答
    prompts = [
        "你是谁？",
        "山东最高的山是？",
        "介绍一下大模型的旋转位置编码。",
    ]

    # 模型路径，指定了模型文件所在的目录路径
    model_path = "XXXX"

    # 设置采样参数以控制生成文本，更多参数详细介绍可见/vllm/sampling_params.py
    # temperature越大，生成结果的随机性越强，top_p过滤掉生成词汇表中概率低于给定阈值的词汇，控制随机性
    # max_tokens表示生成文本的最大长度
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)

    # tensor_parallel_size是模型张量并行的GPU数量，用于加速模型的计算.
    # 8B模型可在单块A100 40G上推理；对于显存较小的显卡，可考虑使用多块GPU并行推理
    tensor_parallel_size = 1
    llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size, trust_remote_code=True, tokenizer_mode='auto')

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # 初始化一个空列表，用于存储对话
    conversations = []
    for prompt in prompts:
        # 使用分词器的apply_chat_template方法将提示用例转换为对话格式；设定为True可打开深思考模式，否则关闭深思考模式
        conversations.append(
            tokenizer.apply_chat_template(conversation=[{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=True)
        )

    # 根据提示生成文本，将对话列表和采样参数传递给LLM的generate方法
    outputs = llm.generate(conversations, sampling_params)

    # 打印输出结果
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

##### 部署OpenAI API服务推理

vLLM可以为 LLM 服务进行部署，这里提供了一个示例：

**启动服务**

```shell
#! /usr/bin/env bash

set -ue

python -m vllm.entrypoints.openai.api_server \
    --model modelpath \
    --tokenizer-mode auto \
    --dtype auto \
    --trust-remote-code \
    --served-model-name 9g \
    --api-key fm9g \
    --gpu-memory-utilization 0.9 \
    --port 8020  \
    --tensor-parallel-size 1
    # tensor_parallel_size是模型张量并行的GPU数量，用于加速模型的计算；
    # 8B模型可在单块A100 40G上推理；对于显存较小的显卡，可考虑使用多块GPU并行推理
```

执行对应指令后，在http://localhost:8020 地址上启动服务，启动成功后终端会出现如下提示：

```shell
INFO:     Started server process [3511795]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8020 (Press CTRL+C to quit)
```

**调用推理API**

启动服务端成功后，重新打开一个终端，可参考执行以下python脚本进行多轮对话：

```python
from openai import OpenAI

client = OpenAI(
    api_key="fm9g",
    base_url="http://localhost:8020/v1",
)
messages = []

def is_chinese(sentence: str):
    for c in sentence:
        if '\u4e00' <= c <= '\u9fff':
            return True
        return False

while True:
    print("开始对话（输入 'quit' 结束）：")
    user_input = input("请输入内容：")
    if user_input.strip().lower() == "quit":
        break

    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="9g",
        messages=messages,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}}
        # 其他生成的超参数
        # max_tokens=200,
        # n = 1,
        # frequency_penalty = 0.8,
        # presence_penalty = 0.9,
        # logit_bias = {}
    )

    full_reply = ""
    for chunk in response:
        try: 
            content = chunk.choices[0].delta.content
        except:
            content = None
        if content is not None:
            print(content.strip() if is_chinese(content) else content, end="", flush=True)
            full_reply += content
    print() 

    messages.append({"role": "assistant", "content": full_reply})
```

#### InfiniLM/InfiniCore推理方法

##### InifiniCore的配置


九源智能计算架构 [InfiniCore](https://github.com/InfiniTensor/InfiniCore) 是一个跨平台统一编程工具集，为不同芯片平台的功能（包括计算、运行时、通信等）提供统一编程接口，是九源推理引擎 [InfiniLM](https://github.com/InfiniTensor/InfiniCore-Documentation) 的计算后端。

**项目依赖**
- Xmake：跨平台自动构建工具，用于编译 InfiniCore 项目。
- gcc-11 以上或者 clang-16：基础编译器，需要支持 C++ 17 标准。
- Python>=3.10
- PyTorch：可选，用于对比测试。
- 各个硬件平台的工具包：请参考各厂商官方文档（如英伟达平台需要安装 CUDA Toolkit）。

**配置与使用**  
- 项目克隆  
由于仓库中含有子模块，所以在克隆时请添加 `--recursive` 或 `--recurse-submodules`。

    ```bash
    git clone --recursive https://github.com/InfiniTensor/InfiniCore.git
    ```
    或者在普通克隆后进行更新：
    ```bash
    git submodule update --init --recursive
    ```
- 环境变量  
    需要设置`INFINI_ROOT` 和 `LD_LIBRARY_PATH` 环境变量，默认`INFINI_ROOT`为`$HOME/.infini`，可以使用以下命令自动配置：
    ```bash
    source scripts/set_env_linux.sh
    ```

**编译安装**
- 一键安装  
    项目`scripts`目录提供了一键安装脚本，使用方式如下：
    ```bash
    cd InfiniCore
    python scripts/install.py [XMAKE_CONFIG_FLAGS]
    # eg： python scripts/install.py --nv-gpu=y --ccl=y
    ```

    参数`XMAKE_CONFIG_FLAGS`是 xmake 构建配置，可配置下列可选项：
    |选项|功能|默认值|
    |----|---|------|
    |--omp=[y/n]|是否使用 OpenMP|y|
    |--cpu=[y/n]|是否编译 CPU 接口实现|y|
    |--nv-gpu=[y/n]|是否编译英伟达 GPU 接口实现|n|
    |--ascend-npu=[y/n]|是否编译昇腾 NPU 接口实现|n|
    |--cambricon-mlu=[y/n]|是否编译寒武纪 MLU 接口实现|n|
    |--metax-gpu=[y/n]|是否编译沐曦 GPU 接口实现|n|
    |--moore-gpu=[y/n]|是否编译摩尔线程 GPU 接口实现|n|
    |--iluvatar-gpu=[y/n]|是否编译沐曦 GPU 接口实现|n|
    |--sugon-dcu=[y/n]|是否编译曙光 DCU 接口实现|n|
    |--kunlun-xpu=[y/n]|是否编译昆仑 XPU 接口实现|n|
    |--ninetoothed=[y/n]|是否编译九齿实现|n|
    |--ccl=[y/n]|是否编译 InfiniCCL 通信库接口实现|n|
- 手动安装  
    除了一键安装之外，也可以尝试手动安装。手动安装的方法如下：  
    1. 项目配置，指定具体的计算卡类型。

        ```bash
        # 可以指定 CUDA 路径， 一般环境变量为 `CUDA_HOME` 或者 `CUDA_ROOT`
        # window系统：--cuda="%CUDA_HOME%"
        # linux系统：--cuda=$CUDA_HOME
        xmake f --nv-gpu=true --cuda=$CUDA_HOME -cv
        ```
    2. 编译安装，默认安装路径为 `$HOME/.infini`。
        ```bash
        xmake build && xmake install
        ```
    3. 安装 C++ 库
        ```bash
        xmake build _infinicore
        xmake install _infinicore
        ```
    4. 安装 python 包
        ```bash
        pip install -e .
        ```
**运行测试**

- 通过` <--cpu | --nvidia>` 指定使用CPU/CUDA算子进行测试。在其余国产平台上，则可以使用 `< --ascend | --kunlun | --metax > `等参数。

- 执行单个算子测试
        
    ```bash
    python test/infiniop/[operator].py [--cpu | --nvidia | --cambricon | --ascend | --iluvatar | --metax | --moore | --kunlun | --Hygon]
    ```

- 执行全部算子测试
        
    ```bash
    python scripts/python_test.py [--cpu | --nvidia | --cambricon | --ascend | --iluvatar | --metax | --moore | --kunlun | --Hygon]
    ``` 

- 执行通信库测试
    ```bash
    # 编译（需要先安装InfiniCCL）：
    xmake build infiniccl-test

    # 在英伟达平台运行测试（会自动使用所有可见的卡）：
    infiniccl-test [--cpu | --nvidia | --cambricon | --ascend | --iluvatar | --metax | --moore | --kunlun | --Hygon]
    ```
    这个测试在激活`--ccl=y`编译选项后才可使用。

##### InfiniLM的配置

九源推理引擎 InfiniLM 是基于 九源智能计算架构 InfiniCore 开发的推理引擎，项目地址：https://github.com/InfiniTensor/InfiniLM  
1. 编译
    ```bash
    cd ~/InfiniLM
    xmake && xmake install
    ```
2. 运行单次推理测试
    ```bash
    python scripts/jiuge.py [--cpu | --nvidia | --cambricon | --ascend | --metax | --moore | --kunlun] /path/to/model_dir [n_device]
    ```
    上面列出的参数中：
    - `--cpu | --nvidia` 等用来指定计算平台。在国产平台上，可以通过` | --cambricon | --ascend | --metax | --moore | --kunlun`等参数指定使用国产计算卡。
    - `/path/to/model_dir` 指定模型的路径，项目使用与huggingface兼容的模型格式
    - `ndevice` 指定张量并行的并行度，具体使用哪几张卡通过环境变量例如 `CUDA_VISABLE_DEVICES` 设定
3. 启动推理服务
    ```bash
    python scripts/launch_server.py --model-path MODEL_PATH --dev {cpu,nvidia,cambricon,ascend,metax,moore} --ndev NDEV --max-batch MAX_BATCH --max-tokens MAX_TOKENS
    ```
    服务参数的含义如下：

    |参数名称|说明|默认|
    |-------|----|----|
    |MODEL_PATH|模型目录||
    |NDEV|使用的卡数量，> 1 表示多卡并行推理|1|
    |MAX_BATCH|推理服务推理的最大batch||
    |MAX_TOKENS|最长序列长度|

4. 服务性能测试

    ```bash
    # 测试推理服务性能
    python scripts/test_perf.py 

    # 测试模型困惑度
    python scripts/test_ppl.py --model-path MODEL_PATH --ndev NDEV --max-batch MAX_BATCH --max-tokens MAX_TOKENS
    ```

### 国产显卡上的推理

在国产显卡上，九格模型使用容器化的形式进行部署和推理。目前，九格模型支持昇腾、沐曦、天数、昆仑芯等多种国产显卡，对应容器的下载链接如下：

|显卡型号|镜像名称|arch|下载链接|
|-------|--------|----|-------|
|昇腾910B3|infinilm:ascend_v0.1.0|aarch64|https://cdn3.infinitensor.com/%E9%95%9C%E5%83%8F/infinilm_ascend_v0.1.0.tar|
|沐曦Mars-X203|infinilm:v0.1.0|aarch64|https://cdn3.infinitensor.com/%E9%95%9C%E5%83%8F/infinilm_metax_v0.1.0.tar|
|天数TG-V200|infinilm:iluvatar_v0.1.0|x86_64|https://cdn3.infinitensor.com/%E9%95%9C%E5%83%8F/infinilm_iluvatar_v0.1.0.tar|
|昆仑芯P800|infinilm:kunlun_v0.1.0|x86_64|https://vid.infinitensor.com/%E9%95%9C%E5%83%8F/infinilm_kunlun_v0.1.0.tar |

#### 容器启动脚本​
##### 昇腾​
```bash
docker load -i infinilm_ascend_v0.1.0.tar
docker run -it -d --net=host --shm-size=1g \
    --name <容器名称> \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    --device=/dev/davinci0 \
    --device=/dev/davinci1 \
    --device=/dev/davinci2 \
    --device=/dev/davinci3 \
    --device=/dev/davinci4 \
    --device=/dev/davinci5 \
    --device=/dev/davinci6 \
    --device=/dev/davinci7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/sbin:/usr/local/sbin:ro \
    -v <模型目录>:/models \
    -v ~:/workspace \
    infinilm:ascend.v0.1.0 bash
```
- `--device`表示容器中挂载哪个卡，其余未指定卡不会被挂载到容器中。
- 不同的容器不能挂载同一张卡，比如，`device0` 如果被容器A占用，在容器B挂载同一张卡会导致两个容器里的`device0` 都报错。


##### 沐曦
```bash
docker load -i infinilm_v0.1.0.tar
docker run -itd \
  --net=host --uts=host --ipc=host \
  --device=/dev/dri --device=/dev/mxcd \
  --privileged=true --group-add video \
  --name <容器名称> \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --shm-size 100gb --ulimit memlock=-1 \
  -v $(pwd):/workspace \
  -v <模型目录>:/models \
  infinilm:v0.1.0 \
  /bin/bash
```

##### 天数
```bash
docker run --name zhangyue_test -it \
    -v /lib/firmware:/lib/firmware \
    -v <工作目录>:/workspace \
    -v /usr/src:/usr/src \
    -v /lib/modules:/lib/modules \
    -v /dev:/dev \
    -v /mnt:/mnt \
    -v <模型目录>:/models \
    --privileged \
    --cap-add=ALL \
    --pid=host \
    --network=host \
    --ipc=host <镜像名称> /bin/bash
```

##### 昆仑芯
```bash
#!/bin/bash
# 设置变量
docker_name="infinilm_v0.1.0"  # 你可以修改为任意容器名称
docker_image="infinilm:kunlun_v0.1.0"
model_path="<模型目录>"     # 替换成你自己的模型路径
XPU_NUM=8

# 构建 XPU 设备映射参数
DOCKER_DEVICE_CONFIG=""
if [ $XPU_NUM -gt 0 ]; then
    for ((idx=0; idx<$XPU_NUM; idx++)); do
        DOCKER_DEVICE_CONFIG+=" --device=/dev/xpu${idx}:/dev/xpu${idx} "
    done
    DOCKER_DEVICE_CONFIG+=" --device=/dev/xpuctrl:/dev/xpuctrl "
fi

# 启动 Docker 容器
docker run -it \
    ${DOCKER_DEVICE_CONFIG} \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --tmpfs /dev/shm:rw,nosuid,nodev,exec,size=32g \
    -v ${model_path}:${model_path} \
    --name ${docker_name} \
    -w /workspace \
    --net=host \
    ${docker_image} bash
```

  - `model_path` 设定为系统保存模型的目录；
  - `/dev/shm` 为临时目录，重启后会被清除

#### 使用容器进行推理

容器中已打包对应平台的九源智能计算架构 InfiniCore 与九源推理引擎 InfiniLM 编译成果，工作目录为容器目录 `/workspace`，下面说明在容器中快速使用InfiniLM推理九格新一代模型的方法：

##### 启动容器

按照上述说明，在选定国产平台上启动对应的容器

##### 克隆代码仓库

```bash
# InfiniCore
git clone --recursive https://github.com/InfiniTensor/InfiniCore.git
# InfiniLM
git clone https://github.com/InfiniTensor/InfiniLM.git
```

##### 进入工作目录

```bash
cd /workspace/InfiniLM
```

##### 单次推理测试

单次推理验证模型推理的可用性，确保后续服务部署的模型可以正常使用。

```bash
python scripts/jiuge.py --{cpu,cambricon,ascend,metax,moore} <path/to/model> ndev
```
单次推理测试的参数说明如下：
  - `--<metax |ascend | ...>` 选择当前的平台
  - `<path/to/model>` 选择模型目录，huggingface 格式的模型即可
  - `ndev` 选择并行度，8b模型可以单卡运行。

##### 部署服务

启动服务前请先关闭防火墙（默认已经关闭了）
```bash
systemctl stop firewalld
```
执行以下脚本启动服务：
```bash
python scripts/launch_server.py \
    --model-path MODEL_PATH \
    --dev {cpu,nvidia,cambricon,ascend,metax,moore} \
    --ndev NDEV \
    --max-batch MAX_BATCH \
    --max-tokens MAX_TOKENS
```
参数说明如下：

|参数名称|说明|默认|
|-------|----|----|
|MODEL_PATH|模型目录||
|NDEV|使用的卡数量，> 1 表示多卡并行推理|1|
|MAX_BATCH|推理服务推理的最大batch||
|MAX_TOKENS|最长序列长度|

服务默认端口为 8000。

##### 测试验证

**使用 OpenAI 接口测试**

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_DEEPSEEK_API_KEY",
    base_url="http://<ip>:8000"
)

response = client.chat.completions.create(
    model="FM9G-8B",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "讲个故事"}
    ],
    stream=True
)

# 正确方式：逐步迭代每一个 stream chunk
for chunk in response:
    if chunk.choices and chunk.choices[0].delta:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)  # 实时打印输出
```
**使用Curl命令测试**
```bash
curl -X POST -H 'Content-Type: application/json' -d '{
     "messages": [
         {
             "role": "user",
             "content": "介绍自己"
         }
     ],
     "model": "FM9G-8B",
     "stream": true
 }' http://localhost:8000/chat/completions
```