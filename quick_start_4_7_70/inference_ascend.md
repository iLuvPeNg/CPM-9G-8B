# vllm-ascend 九格适配版安装和推理指南

此文档介绍了vllm-ascend 九格适配版的安装和推理方法，包括模型下载、环境配置和使用openai api进行推理的方法。   

## 模型下载

9G4B/7B/70B版本模型下载链接可参阅此处。

| 模型  | 模型下载链接                                                                               |
| --- | ------------------------------------------------------------------------------------ |
| 4B  | [🔗点击此处下载](https://thunlp-model.oss-cn-wulanchabu.aliyuncs.com/9G4B.tar)             |
| 7B  | [🔗点击此处下载](https://thunlp-model.oss-cn-wulanchabu.aliyuncs.com/9G7B_MHA.tar)         |
| 70B | [🔗请在发行版中下载](https://www.osredm.com/jiuyuan/CPM-9G-8B/releases) |

此处提供的下载链接与[仓库首页](https://www.osredm.com/jiuyuan/CPM-9G-8B)提供的模型下载链接相同，如已下载则无需重复下载。 

## 环境配置

目前九格模型在昇腾910B NPU、arm64 CPU、OpenEuler 22.03上完成了适配和测试。在运行以下步骤前，请确认以下基础驱动和软件安装完成：

| 依赖项        | 版本         |
| ---------- | ---------- |
| Ascend HDK | >= 24.1RC1 |
| CANN       | >= 8.1.rc1 |

如果这些基础驱动和软件未就绪，可参阅[原版vllm-ascend安装指南](https://vllm-ascend.readthedocs.io/en/v0.7.3-dev/installation.html)和[晟腾环境安装指南](https://ascend.github.io/docs/sources/ascend/quick_install.html)进行配置。

完成模型下载后，需要安装所需的各项依赖。九格4B、7B、70B模型的推理依赖完全相同。环境配置步骤分为Conda环境安装、基础依赖项和Pytorch安装、vllm安装三步。

#### conda 环境安装

使用python 3.10.16 创建conda环境：

```shell
conda create -n fm-9g python=3.10
```

激活环境：

```shell
conda activate fm-9g
```

#### 安装基础依赖项和Pytorch

执行以下命令，可安装此版本vllm-ascend需求的基础依赖项：

```shell
pip install decorator attrs psutil absl-py cloudpickle ml-dtypes scipy tornado datamodel_code_generator setuptools numpy==1.26.0
```

之后安装pytorch和torch-npu

```shell
pip install torch==2.5.1
pip install torch-npu==2.5.1
```

您也可以执行

```shell
pip install -r requirements_ascend.txt 
```

一键安装基础依赖项、pytorch和torch-npu。

#### 安装vllm

使用vllm进行推理需要使用我们预编译的vllm和vllm-ascend whl安装包。此安装包在昇腾910B NPU、arm64 CPU、Ascend HDK 24.1RC2、 python3.10环境下编译，可安装后执行推理。
安装包下载链接如下：

| 安装包         | 安装包下载链接                                                        |
| ----------- | -------------------------------------------------------------- |
| vllm        | [🔗点击此处下载](https://drive.weixin.qq.com/s?k=AKIAqQfNADgOve1QcY) |
| vllm-ascend | [🔗点击此处下载](https://drive.weixin.qq.com/s?k=AKIAqQfNADg0NMD0RP) |

执行以下命令来安装：

```shell
pip install vllm-0.1.dev3+g9bf8719-cp310-cp310-linux_aarch64.whl
pip install vllm_ascend-0.1.dev0+d20250605-py3-none-any.whl
```

## OpenAI API推理

使用vllm+vllm-ascend可以将模型部署为LLM服务，可通过网络请求响应用户输入。这里演示了使用vllm部署服务，使用opanai api进行推理的流程：

#### 启动服务

```shell
#! /usr/bin/env bash

set -ue

model_path="ENTER YOUR MODEL PATH"

python -m vllm.entrypoints.openai.api_server \
    --model $model_path \
    --tokenizer-mode auto \
    --dtype auto \
    --trust-remote-code \
    --served-model-name 9g \
    --api-key fm9g \
    --gpu-memory-utilization 0.9 \
    --port 8020  \
    --tensor-parallel-size 1
    # tensor_parallel_size是模型张量并行的GPU数量，用于加速模型的计算；
    # 对于70B模型，可考虑使用多块GPU并行推理
```

此处`model_path`参数需指定为pytorch_model.bin文件**所在目录**的路径（如权重保存为多个safetensors文件，则为这些safetensors文件所在目录的路径），注意不是pytorch_model.bin文件本身的路径。
执行对应指令后，服务会在http://localhost:8020 地址上启动，启动成功后终端会出现如下提示：

```shell
INFO:     Started server process [3511795]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8020 (Press CTRL+C to quit)
```

#### 调用推理API

```python
from openai import OpenAI
client = OpenAI(
    api_key="fm9g",
    base_url="http://localhost:8020/v1",
)
messages = []
while True:
    print("开始对话（输入 'quit' 结束）：")
    user_input = input("请输入内容：")
    if user_input.strip().lower() == "quit":
        break
    messages.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(
        model="9g",
        messages=messages,
        # 其他生成的超参数，看需求来加
        stream=True,
        max_tokens=200,
        temperature=0.8, 
        top_p=0.95, 
    )
    full_reply = ""
    for chunk in response:
        try: 
            content = chunk.choices[0].delta.content
        except:
            content = None
        if content is not None:
            print(content, end="")
            full_reply += content
    print() 
    messages.append({"role": "assistant", "content": full_reply})
```

## 离线推理

此脚本适用于vllm离线推理。同样，在指定路径时，需指定pytorch_model.bin文件**所在目录**的路径。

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
    # 4B模型可在单个NPU上推理；对于70B模型，可考虑使用多块GPU并行推理
    tensor_parallel_size = 1
    llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size, trust_remote_code=True, tokenizer_mode='auto')

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # 初始化一个空列表，用于存储对话
    conversations = []
    for prompt in prompts:
        # 使用分词器的apply_chat_template方法将提示用例转换为对话格式
        conversations.append(
            tokenizer.apply_chat_template(conversation=[{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        )

    # 根据提示生成文本，将对话列表和采样参数传递给LLM的generate方法
    outputs = llm.generate(conversations, sampling_params)

    # 打印输出结果
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```