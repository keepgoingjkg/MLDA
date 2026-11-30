from cProfile import label
# from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
# from qwen_vl_utils import process_vision_info
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
import yaml 
import time
from composition_dataset import CompositionDataset
from copy import deepcopy
from itertools import product
from PIL import Image
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torch.nn.functional as F
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
import torchvision.models as models
import json
import os
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = "cuda" if torch.cuda.is_available() else "cpu"

model_path = 'your local model path'

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True
)

def process_answer(answer):
    lines = []
    for line in answer.split('\n'):
        line = line.strip()
        if line and (line.startswith('-') or line.startswith('•') or line[0].isdigit()):

            clean_line = line.lstrip('-• 1234567890.').strip()
            if clean_line:
                lines.append(clean_line)
    return lines if lines else [answer.strip()] 



def split_answer(s):
    lines = s.strip().split('\n')
    result = []
    for line in lines:
        if line.startswith('- '):
            line = line[2:]
        sub_items = line.split('. ')
        result.extend(sub_items)
    
    if result and not result[-1].endswith('.'):
        result[-1] += '.'
    
    result = [item + '. ' if item and not item.endswith('.') else item for item in result]
    return result


def extract_descriptions(ret):
    descriptions = []
    assistant_seen = False
    for item in ret:
        if item == 'assistant':
            assistant_seen = True
            continue
        if assistant_seen:

            if item and item.strip():
                descriptions.append(f"- {item.strip()}")
    return descriptions



def get_cls_descs_single_question(args, classname, question, num_descriptions, dataset_name):
    
    
    SYS_PROMPT = (
        "You are a helpful Q&A assistant to describe or identify something. "
        "Answer in several INDEPENDENT sentences like the following examples. "
        "Respond without using any pronouns. "
        "Instead, try to refer to individuals or objects using their names or by using other descriptive terms. "
        "Use visually descriptive phrases and include synonymous expressions for attributes when appropriate (e.g., 'small' can also be 'tiny' or 'little'). "
        "Also, provide answers in the form of independent sentences. "
        "Each description should emphasize both the attribute and object distinctly. "
        "Each line of your answer should be in one sentence and not too long."
        "Each line of your answer should be a complete, concise sentence."
    )

    EXAMPLE_Q_1 = "Q: How do you describe a small cat?"
    EXAMPLE_A_1 = (
        "- A small cat has a compact and delicate body structure.\n"
        "- A tiny cat often has proportionally large eyes and ears.\n"
        "- The fur of a small cat can appear sleek or fluffy depending on its breed.\n"
        "- A little cat typically moves lightly and gracefully.\n"
        "- A small cat displays finer bone structure and smaller paws.\n"
        "- A little cat usually has a short and fine tail compared to larger cats."
    )

    EXAMPLE_Q_2 = "Q: Describe what a canvas ankle boot looks like."
    EXAMPLE_A_2 = (
        "- A canvas ankle boot is made of durable woven fabric material.\n"
        "- A canvas ankle boot covers the foot and extends just above the ankle.\n"
        "- A canvas ankle boot often has visible stitching along the seams.\n"
        "- A canvas ankle boot may feature laces or straps on the front for fastening.\n"
        "- The sole of a canvas ankle boot is typically made of rubber or synthetic material.\n"
        "- A canvas ankle boot often has a casual and utilitarian appearance."
    )

                    
    user_question = f"{question.format(classname)}"  
    messages = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": EXAMPLE_Q_1},
        {"role": "assistant", "content": EXAMPLE_A_1},
        {"role": "user", "content": EXAMPLE_Q_2},
        {"role": "assistant", "content": EXAMPLE_A_2},
        {"role": "user", "content": user_question},
        {"role": "user", "content": f"Answer only about the object in the last question. Provide {num_descriptions} independent sentences describing it."}
    ]


    text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)


    if "Assistant:" in generated_text:
        answer = generated_text.split("Assistant:")[-1].strip()
    else:
        answer = generated_text

    ret = process_answer(answer)

    start_index = 25 
    lines = [line for line in ret[start_index:] if len(line.split()) >= 3]

    if len(lines) >= num_descriptions:
        return lines[:num_descriptions]
    else:
        repeated = (lines * ((num_descriptions // len(lines)) + 1))[:num_descriptions]
        return repeated

def process_answer(answer):
    lines = [line.strip('- ') for line in answer.split('\n') if line.strip()]
    return lines

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt_folder', type=str, help='The root folder to save generated prompts.')
    
    parser.add_argument('--question_file', type=str, default='DA_ut.yaml', help='The output YAML file.')
    parser.add_argument('--desc_count', type=int, default=80, help='Minimum number of descriptions for each class to generate.')
    args = parser.parse_args()
    
    save_dir = os.path.join(args.prompt_folder, "qwen2llm_local")
    question_path = os.path.join(save_dir, args.question_file)
    with open(question_path, 'r') as f:
        dataset_questions = yaml.load(f, yaml.FullLoader)
        
   
    dataset = "ut-zappos"
    dataset_path =  "your dataset path"
    open_world = True


    print('loading validation dataset')
    val_dataset = CompositionDataset(dataset_path,
                                     phase='val',
                                     split='compositional-split-natural',
                                     open_world=open_world,)

    allattrs = val_dataset.attrs
    allobj = val_dataset.objs
    classes = [cla.replace(".", " ").lower() for cla in allobj]
    attributes = [attr.replace(".", " ").lower() for attr in allattrs]


    get_classnames = list(product(classes, attributes))
    
    for dataset_name, questions in dataset_questions.items():
        print(f"{dataset_name}: classes to generate.")
        
        data = {}
        with tqdm(get_classnames, desc="Generating descriptions", unit="class") as pbar:
            for comp_classname in pbar:
                classname = f"{comp_classname[1]} {comp_classname[0]}"
                descriptions = []
                gen_questions = iter(questions)
                while len(descriptions) < args.desc_count:
                    try:
                        question = next(gen_questions)
                        single_descs = get_cls_descs_single_question(args, classname, question, num_descriptions=50, dataset_name=dataset_name)
                        descriptions.extend(single_descs)
                    except StopIteration:
                        gen_questions = iter(questions)
                data.update({classname: descriptions})
            
            save_path = os.path.join(save_dir, f'{dataset_name}_new2.json')
            with open(save_path, 'w') as f:
                json.dump(data, f)