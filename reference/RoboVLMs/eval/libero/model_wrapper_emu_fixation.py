import json
import os
import torch
import numpy as np
from queue import Queue
from PIL import Image

from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.generation import LogitsProcessorList, PrefixConstrainedLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor
import sys
sys.path.append("/data/user/wsong890/user68/project/UniVLA/reference/Emu3")
from emu3.mllm import Emu3Tokenizer, Emu3ForCausalLM, Emu3Processor
from emu3.mllm import Emu3MoE
from transformers import LogitsProcessor
from emu3.sampling import get_mask_chedule
import time
import logging
import matplotlib.pyplot as plt
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(name)s - %(levelname)s - %(message)s]"
)
logger = logging.getLogger(__name__)
class ActionIDConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        """
        :param allowed_token_ids: 允许的token ID列表
        """
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        # 创建掩码：允许的token位置为True，其他为False
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if mask.ndim == 1:
            mask[self.allowed_token_ids] = True
        else:
            mask[:, self.allowed_token_ids] = True
        
        # 将不允许的token概率设为负无穷
        scores[~mask] = -float("inf")
        return scores

class EmuVLAModel:
    # model option
    def __init__(
        self,
        emu_hub,
        vq_hub,
        vision_hub,
        device,
        fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",
    ):

        self.emu_hub = emu_hub
        self.vq_hub = vq_hub
        self.vision_hub = vision_hub
        self.device = device

        ## hard code here
        self.window_size = 2
        self.predict_action_frames = 10
        self.context_frames = 1
        self.predict_frames = 1
        self.action_dim = 7
        self.use_gripper = True
        self.use_fast = True
        self.use_one_step = False
        # self.eoa_token_id = 151845
        self.boa_token_id = 151844
        self.eoa_token_id = 151845
        self.boi_token_id = 151852
        self.bos_token_id = 151849
        self.bov_token_id = 151854
        self.eof_token_id = 151847
        self.eoi_token_id = 151853
        self.eol_token_id = 151846
        self.eos_token_id = 151850
        self.eov_token_id = 184621
        self.img_token_id = 151851
        self.use_cot = False  # always disable CoT
        self.fast_path = fast_path

        self.video_mode = True
        self.debug_image = False
        self.image_save_dir = None
        self.count = 0
        self.last_subgoal_index = None
        self.last_subgoal_image_path = ""
        self.last_subgoal_wrist_image_path = ""
        self.last_subgoal_prob_path = ""
        self.last_subgoal_token_ids_path = ""
        self.last_subgoal_token_count = 0
        self.last_subgoal_save_status = ""
        self.subgoal_extract_mode = "boundary_repair"
        self.current_fixed_visual_token_ids = None
        self.current_fixed_subgoal_token_ids = None
        self.current_fixed_subgoal_image_path = ""
        self.current_fixed_subgoal_wrist_image_path = ""
        self.current_fixed_subgoal_token_ids_path = ""
        self.current_fixed_subgoal_index = None
        self.current_fixed_subgoal_token_count = 0
        self.current_fixed_wrist_subgoal_token_ids = None
    
        # load model and tokenizer
        self.init_config(device=device)
        self.image_processor.min_pixels = 80 * 80

        self.kwargs = dict(
            mode='VLA',
            padding="longest",
        )
        if self.use_fast:
            self.GENERATION_CONFIG = GenerationConfig(
                    pad_token_id=self.model.config.pad_token_id,
                    bos_token_id=self.model.config.bos_token_id,
                    eos_token_id=self.eoa_token_id,
                    do_sample=False,
                )
        else:
            self.GENERATION_CONFIG = GenerationConfig(
                use_cache=True,
                eos_token_id=self.model.config.eos_token_id,
                pad_token_id=self.model.config.pad_token_id,
                max_new_tokens=800,
                do_sample=True,
                top_k=2048,
                temperature=0.8,
            )

    def init_config(self, device):
        
        self.model = Emu3MoE.from_pretrained(
            self.emu_hub,
            torch_dtype=torch.bfloat16,
            attn_implementation=None,
            trust_remote_code=True,
        )
        # self.model = Emu3MoE.from_pretrained(
        #     self.emu_hub,
        #     torch_dtype=torch.bfloat16,
        #     attn_implementation="flash_attention_2",
        #     trust_remote_code=True,
        # )
        self.model.to(device).eval()

        self.tokenizer = Emu3Tokenizer.from_pretrained(
            self.vq_hub,#文本tokenizer
            model_max_length=self.model.config.max_position_embeddings,
            padding_side="right",
            use_fast=False,
        )
        self.image_processor = AutoImageProcessor.from_pretrained(self.vision_hub, trust_remote_code=True)
        self.image_tokenizer = AutoModel.from_pretrained(self.vision_hub, trust_remote_code=True).to(device).eval()#图像tokenizer
        self.processor = Emu3Processor(self.image_processor, self.image_tokenizer, self.tokenizer)

        # fast tokenization
        # fast_path = "/data/user/wsong890/user68/project/UniVLA/pretrain/fast"
        self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)

        self.rgb_list = []
        self.hand_rgb_list = []
        self.action_hist_list = []
        self.rollout_step_counter = 0

        self.vision_queue = Queue(maxsize=self.window_size)
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)

    
    def add_image(self, image):
        if self.vision_queue.full():
            self.vision_queue.get()
        self.vision_queue.put(image)
    
    def get_history(self):
        return list(self.vision_queue.queue) 

    def add_action(self, action):
        if self.action_queue.full():
            self.action_queue.get()
        self.action_queue.put(action)
    
    def get_action_history(self):
        return list(self.action_queue.queue)


    def reset(self):

        self.rgb_list = []
        self.hand_rgb_list = []
        self.rollout_step_counter = 0
        self.action_hist_list = []

        while not self.vision_queue.empty():
            self.vision_queue.get()
        while not self.vision_gripper_queue.empty():
            self.vision_gripper_queue.get()
        while not self.action_queue.empty():
            self.action_queue.get()
        self.last_subgoal_index = None
        self.last_subgoal_image_path = ""
        self.last_subgoal_wrist_image_path = ""
        self.last_subgoal_prob_path = ""
        self.last_subgoal_token_ids_path = ""
        self.last_subgoal_token_count = 0
        self.last_subgoal_save_status = ""
        self.current_fixed_visual_token_ids = None
        self.current_fixed_subgoal_token_ids = None
        self.current_fixed_subgoal_image_path = ""
        self.current_fixed_subgoal_wrist_image_path = ""
        self.current_fixed_subgoal_token_ids_path = ""
        self.current_fixed_subgoal_index = None
        self.current_fixed_subgoal_token_count = 0
        self.current_fixed_wrist_subgoal_token_ids = None

    def preprocess(self, image,img_size=(200,200),wrist_img_size=(200,200)):
        # preprocess image
        agent_view = image['full_image']
        agent_view = Image.fromarray(agent_view)
        # agent_view = agent_view.resize((200, 200))
        agent_view = agent_view.resize(img_size)
        image_x = self.image_processor(agent_view, return_tensors="pt")["pixel_values"].cuda()
        image_code = self.image_tokenizer.encode(image_x)

        gripper_code = None
        if "wrist_image" in image:
            gripper_view = image['wrist_image']
            gripper_view = Image.fromarray(gripper_view)
            # gripper_view = gripper_view.resize((200, 200))
            gripper_view = gripper_view.resize(wrist_img_size)
            gripper_x = self.image_processor(gripper_view, return_tensors="pt")["pixel_values"].cuda()  
            gripper_code = self.image_tokenizer.encode(gripper_x)

        return (
            image_code,
            gripper_code,
        )

    def _format_subgoal_stem(self, stage_tag=""):
        if getattr(self, "current_episode", None) is not None and getattr(self, "current_task_id", None) is not None:
            return f"task{self.current_task_id:02d}_ep{self.current_episode:03d}_subgoal{stage_tag}_{self.count:03d}"
        if getattr(self, "current_episode", None) is not None:
            return f"ep{self.current_episode:03d}_subgoal{stage_tag}_{self.count:03d}"
        return f"subgoal{stage_tag}_{self.count:03d}"

    def _extract_visual_token_blocks(self, seq):
        if seq is None:
            return []
        t = seq.detach()
        if t.ndim == 2:
            t = t[0]
        if t.ndim != 1:
            return []
        valid_mask = (t >= self.bov_token_id) & (t <= self.eov_token_id)
        positions = torch.where(valid_mask)[0]
        if int(positions.numel()) <= 0:
            return []
        blocks = []
        start = int(positions[0].item())
        prev = start
        for idx in positions[1:]:
            cur = int(idx.item())
            if cur != prev + 1:
                blocks.append(t[start : prev + 1])
                start = cur
            prev = cur
        blocks.append(t[start : prev + 1])
        return blocks

    def _expected_visual_token_side(self, image_size, default_side):
        if not image_size:
            return int(default_side)
        try:
            width = float(image_size[0])
        except Exception:
            return int(default_side)
        if width <= 0:
            return int(default_side)
        return max(1, int(round(width / 8.0)))

    def _expected_main_token_side(self):
        return self._expected_visual_token_side(getattr(self, "img_size", (200, 200)), default_side=25)

    def _expected_wrist_token_side(self):
        return self._expected_visual_token_side(getattr(self, "wrist_img_size", (80, 80)), default_side=10)

    def _split_visual_views_from_blocks(self, visual_blocks):
        if not visual_blocks:
            return {"main": None, "wrist": None}

        flats = []
        for block in visual_blocks:
            if block is None or int(block.numel()) <= 0:
                continue
            flats.append((block - self.bov_token_id).reshape(-1))
        if not flats:
            return {"main": None, "wrist": None}

        main_side = self._expected_main_token_side()
        wrist_side = self._expected_wrist_token_side()
        main_count = int(main_side * main_side)
        wrist_count = int(wrist_side * wrist_side)

        if len(flats) >= 2:
            order = sorted(range(len(flats)), key=lambda idx: int(flats[idx].numel()), reverse=True)
            main_flat = flats[order[0]]
            wrist_flat = flats[order[1]] if len(order) > 1 else None
        else:
            main_flat = flats[0]
            wrist_flat = None

        if wrist_flat is None and main_flat is not None and int(main_flat.numel()) > main_count:
            wrist_flat = main_flat[main_count : main_count + wrist_count]
            main_flat = main_flat[:main_count]

        if main_flat is not None and int(main_flat.numel()) > main_count:
            main_flat = main_flat[:main_count]
        if wrist_flat is not None and wrist_count > 0 and int(wrist_flat.numel()) > wrist_count:
            wrist_flat = wrist_flat[:wrist_count]

        return {"main": main_flat, "wrist": wrist_flat}

    def _extract_subgoal_view_tokens(self, token_seq):
        seg = self._extract_subgoal_segment_info(token_seq)
        if seg is None:
            return {"main": None, "wrist": None, "combined": None}
        views = self._split_visual_views_from_blocks(self._extract_visual_token_blocks(seg["tokens_raw"]))
        main_flat = views.get("main", None)
        wrist_flat = views.get("wrist", None)
        combined = None
        if main_flat is not None and wrist_flat is not None:
            combined = torch.cat([main_flat.reshape(-1), wrist_flat.reshape(-1)], dim=0)
        elif main_flat is not None:
            combined = main_flat.reshape(-1)
        elif wrist_flat is not None:
            combined = wrist_flat.reshape(-1)
        return {"main": main_flat, "wrist": wrist_flat, "combined": combined}

    def _decode_flat_visual_tokens_to_image(self, flat_tokens, token_side):
        if flat_tokens is None:
            return None
        token_side = int(token_side)
        if token_side <= 0:
            return None
        need = int(token_side * token_side)
        if int(flat_tokens.numel()) < need:
            return None

        tokenizer_device = next(self.image_tokenizer.parameters()).device
        image_tokens = flat_tokens[:need].view(-1, token_side, token_side).to(tokenizer_device)
        with torch.no_grad():
            recon = self.image_tokenizer.decode(image_tokens)
        recon_images = self.image_processor.postprocess(recon)["pixel_values"]
        if len(recon_images) == 0:
            return None
        return recon_images[0].convert("RGB")

    def _decode_subgoal_wrist_image(self, token_seq):
        views = self._extract_subgoal_view_tokens(token_seq)
        return self._decode_flat_visual_tokens_to_image(
            views.get("wrist", None),
            token_side=self._expected_wrist_token_side(),
        )

    def _extract_subgoal_segment_info(self, token_seq):
        t = token_seq.detach().reshape(-1)
        img_positions = torch.where(t == torch.tensor(self.img_token_id, dtype=t.dtype, device=t.device))[0]
        eof_positions = torch.where(t == torch.tensor(self.eof_token_id, dtype=t.dtype, device=t.device))[0]
        boi_positions = torch.where(t == torch.tensor(self.boi_token_id, dtype=t.dtype, device=t.device))[0]
        eoi_positions = torch.where(t == torch.tensor(self.eoi_token_id, dtype=t.dtype, device=t.device))[0]
        boa_positions = torch.where(t == torch.tensor(self.boa_token_id, dtype=t.dtype, device=t.device))[0]

        start = None
        end = None
        source_mode = ""

        boi_list = [int(x.item()) for x in boi_positions]
        eoi_list = [int(x.item()) for x in eoi_positions]
        if len(boa_positions) > 0:
            image_end_limit = int(boa_positions[0].item())
            boi_list = [x for x in boi_list if x < image_end_limit]
            eoi_list = [x for x in eoi_list if x < image_end_limit]
        if boi_list and eoi_list and eoi_list[-1] > boi_list[0]:
            start = int(boi_list[0]) + 1
            end = int(eoi_list[-1])
            source_mode = "boi_to_last_eoi_before_boa"
        elif len(img_positions) > 0 and len(eof_positions) > 0:
            img0 = int(img_positions[0].item())
            eof_after = [int(x.item()) for x in eof_positions if int(x.item()) > img0]
            if eof_after:
                start = img0 + 1
                end = int(eof_after[0])
                source_mode = "img_to_first_eof"

        if start is not None and end is not None and end > start:
            return {
                "start": start,
                "end": end,
                "source_mode": source_mode,
                "tokens_raw": t[start:end].view(1, -1),
            }

        # 2-stage image denoising can emit raw image-vocab tokens without IMG/EOF wrappers.
        raw_valid = t[(t >= self.bov_token_id) & (t <= self.eov_token_id)].reshape(-1)
        if raw_valid.numel() >= 625:
            return {
                "start": 0,
                "end": 625,
                "tokens_raw": raw_valid[:625].view(1, -1),
            }
        return None

    def _extract_subgoal_flat_tokens_info_positional(self, token_seq):
        t = token_seq.detach().reshape(1, -1)
        eoi_index = torch.where(t == torch.tensor(self.eoi_token_id, dtype=t.dtype, device=t.device))
        if len(eoi_index[1]) <= 0:
            return None

        target_eoi_idx = 2 if len(eoi_index[1]) > 2 else -1
        end_exclusive = int(eoi_index[1][target_eoi_idx].item()) - 1
        start = max(0, end_exclusive - 625)
        raw = t[:, start:end_exclusive].reshape(-1)
        if raw.numel() <= 0:
            return None

        valid_mask = (raw >= self.bov_token_id) & (raw <= self.eov_token_id)
        valid = raw[valid_mask]
        valid_count = int(valid.numel())
        raw_len = int(raw.numel())

        if valid_count <= 0:
            flat = torch.zeros(625, dtype=raw.dtype, device=raw.device)
            return {
                "flat": flat,
                "valid_count": 0,
                "source": "legacy_eoi_idx2_back625" if target_eoi_idx == 2 else "legacy_eoi_last_back625",
                "kind": f"approx_positional_zero_fill_{raw_len}_to625",
            }

        repaired = raw.clone()
        valid_positions = torch.where(valid_mask)[0]
        first_valid = int(valid_positions[0].item())
        repaired[:first_valid] = repaired[first_valid]
        prev_token = repaired[first_valid].clone()
        for idx in range(first_valid + 1, raw_len):
            if bool(valid_mask[idx]):
                prev_token = repaired[idx].clone()
            else:
                repaired[idx] = prev_token

        invalid_count = int((~valid_mask).sum().item())
        if raw_len >= 625:
            flat = (repaired[:625] - self.bov_token_id).reshape(-1)
            kind = (
                "exact_positional_625"
                if invalid_count == 0 and raw_len == 625
                else f"approx_positional_replace_{invalid_count}_within_{raw_len}_to625"
            )
            return {
                "flat": flat,
                "valid_count": valid_count,
                "source": "legacy_eoi_idx2_back625" if target_eoi_idx == 2 else "legacy_eoi_last_back625",
                "kind": kind,
            }

        padded = torch.cat([repaired, repaired[-1].repeat(625 - raw_len)], dim=0)
        flat = (padded - self.bov_token_id).reshape(-1)
        kind = f"approx_positional_replace_{invalid_count}_and_pad_{raw_len}_to625"
        return {
            "flat": flat,
            "valid_count": valid_count,
            "source": "legacy_eoi_idx2_back625" if target_eoi_idx == 2 else "legacy_eoi_last_back625",
            "kind": kind,
        }

    def _extract_subgoal_flat_tokens_info_onestage_layout(self, token_seq):
        t = token_seq.detach().reshape(1, -1)
        img_index = torch.where(t == torch.tensor(self.img_token_id, dtype=t.dtype, device=t.device))
        boi_index = torch.where(t == torch.tensor(self.boi_token_id, dtype=t.dtype, device=t.device))
        eoi_index = torch.where(t == torch.tensor(self.eoi_token_id, dtype=t.dtype, device=t.device))
        boa_index = torch.where(t == torch.tensor(self.boa_token_id, dtype=t.dtype, device=t.device))
        eoa_index = torch.where(t == torch.tensor(self.eoa_token_id, dtype=t.dtype, device=t.device))

        if len(img_index[1]) <= 0 or len(boi_index[1]) <= 0 or len(eoi_index[1]) <= 2 or len(boa_index[1]) <= 0 or len(eoa_index[1]) <= 0:
            return None

        target_eoi = int(eoi_index[1][2].item())
        action_start = int(boa_index[1][0].item())
        action_end = int(eoa_index[1][0].item()) + 1
        end_exclusive = target_eoi - 1
        start = max(0, end_exclusive - 625)

        if not (start < end_exclusive <= action_start < action_end):
            return None

        raw = t[:, start:end_exclusive].reshape(-1)
        if raw.numel() <= 0:
            return None

        valid_mask = (raw >= self.bov_token_id) & (raw <= self.eov_token_id)
        valid = raw[valid_mask]
        valid_count = int(valid.numel())
        raw_len = int(raw.numel())

        if valid_count <= 0:
            flat = torch.zeros(625, dtype=raw.dtype, device=raw.device)
            return {
                "flat": flat,
                "valid_count": 0,
                "source": "legacy_onestage_eoi_idx2_back625",
                "kind": f"approx_onestage_layout_zero_fill_{raw_len}_to625",
            }

        repaired = raw.clone()
        valid_positions = torch.where(valid_mask)[0]
        first_valid = int(valid_positions[0].item())
        repaired[:first_valid] = repaired[first_valid]
        prev_token = repaired[first_valid].clone()
        for idx in range(first_valid + 1, raw_len):
            if bool(valid_mask[idx]):
                prev_token = repaired[idx].clone()
            else:
                repaired[idx] = prev_token

        invalid_count = int((~valid_mask).sum().item())
        if raw_len >= 625:
            flat = (repaired[:625] - self.bov_token_id).reshape(-1)
            kind = (
                "exact_onestage_layout_625"
                if invalid_count == 0 and raw_len == 625
                else f"approx_onestage_layout_replace_{invalid_count}_within_{raw_len}_to625"
            )
            return {
                "flat": flat,
                "valid_count": valid_count,
                "source": "legacy_onestage_eoi_idx2_back625",
                "kind": kind,
            }

        padded = torch.cat([repaired, repaired[-1].repeat(625 - raw_len)], dim=0)
        flat = (padded - self.bov_token_id).reshape(-1)
        return {
            "flat": flat,
            "valid_count": valid_count,
            "source": "legacy_onestage_eoi_idx2_back625",
            "kind": f"approx_onestage_layout_replace_{invalid_count}_and_pad_{raw_len}_to625",
        }

    def _extract_subgoal_flat_tokens_info(self, token_seq):
        mode = str(getattr(self, "subgoal_extract_mode", "boundary_repair") or "boundary_repair").lower().strip()
        if mode in {"legacy_onestage_layout", "onestage_positional", "legacy_onestage_positional"}:
            info = self._extract_subgoal_flat_tokens_info_onestage_layout(token_seq)
            if info is not None:
                return info
        if mode in {"legacy_positional", "positional_eoi", "eoi_back625"}:
            info = self._extract_subgoal_flat_tokens_info_positional(token_seq)
            if info is not None:
                return info

        seg = self._extract_subgoal_segment_info(token_seq)
        if seg is not None:
            views = self._extract_subgoal_view_tokens(token_seq)
            main_flat = views.get("main", None)
            if main_flat is not None and int(main_flat.numel()) > 0:
                main_count = int(main_flat.numel())
                if main_count >= 625:
                    kind = "exact_625" if main_count == 625 else f"exact_truncated_{main_count}_to625"
                    return {
                        "flat": main_flat[:625].reshape(-1),
                        "valid_count": min(main_count, 625),
                        "source": "segment_main_view",
                        "kind": kind,
                    }
                padded = torch.cat([main_flat.reshape(-1), main_flat.reshape(-1)[-1].repeat(625 - main_count)], dim=0)
                return {
                    "flat": padded[:625].reshape(-1),
                    "valid_count": main_count,
                    "source": "segment_main_view",
                    "kind": f"approx_pad_main_view_{main_count}_to625",
                }
        raw = seg["tokens_raw"].reshape(-1) if seg is not None else token_seq.detach().reshape(-1)
        valid_mask = (raw >= self.bov_token_id) & (raw <= self.eov_token_id)
        valid = raw[valid_mask]
        valid_count = int(valid.numel())
        source = "segment" if seg is not None else "full_seq"

        if seg is None:
            if valid_count >= 625:
                kind = "approx_fullseq_compact_625" if valid_count == 625 else f"approx_fullseq_compact_{valid_count}_to625"
                flat = (valid[:625] - self.bov_token_id).reshape(-1)
                return {"flat": flat, "valid_count": valid_count, "source": source, "kind": kind}
            if valid_count > 0:
                pad_token = valid[-1]
                padded = torch.cat([valid, pad_token.repeat(625 - valid.numel())], dim=0)
                flat = (padded - self.bov_token_id).reshape(-1)
                return {
                    "flat": flat,
                    "valid_count": valid_count,
                    "source": source,
                    "kind": f"approx_fullseq_compact_pad_{valid_count}_to625",
                }
            flat = torch.zeros(625, dtype=raw.dtype, device=raw.device)
            return {"flat": flat, "valid_count": 0, "source": source, "kind": "approx_zero_fill_0_to625"}

        raw_len = int(raw.numel())
        if valid_count <= 0:
            flat = torch.zeros(625, dtype=raw.dtype, device=raw.device)
            return {"flat": flat, "valid_count": 0, "source": source, "kind": "approx_zero_fill_0_to625"}

        repaired = raw.clone()
        valid_positions = torch.where(valid_mask)[0]
        first_valid = int(valid_positions[0].item())
        repaired[:first_valid] = repaired[first_valid]
        prev_token = repaired[first_valid].clone()
        for idx in range(first_valid + 1, raw_len):
            if bool(valid_mask[idx]):
                prev_token = repaired[idx].clone()
            else:
                repaired[idx] = prev_token

        invalid_count = int((~valid_mask).sum().item())
        if raw_len >= 625:
            flat = (repaired[:625] - self.bov_token_id).reshape(-1)
            if invalid_count == 0:
                kind = "exact_625" if raw_len == 625 else f"exact_truncated_{raw_len}_to625"
            else:
                kind = f"approx_inplace_replace_{invalid_count}_within_{raw_len}_to625"
            return {"flat": flat, "valid_count": valid_count, "source": source, "kind": kind}

        padded = torch.cat([repaired, repaired[-1].repeat(625 - raw_len)], dim=0)
        flat = (padded - self.bov_token_id).reshape(-1)
        if invalid_count == 0:
            kind = f"approx_pad_valid_{raw_len}_to625"
        else:
            kind = f"approx_inplace_replace_{invalid_count}_and_pad_{raw_len}_to625"
        return {"flat": flat, "valid_count": valid_count, "source": source, "kind": kind}

    def _extract_subgoal_flat_tokens(self, token_seq):
        info = self._extract_subgoal_flat_tokens_info(token_seq)
        if info is None:
            return None
        return info["flat"]

    def _save_debug_subgoal(self, token_seq, stage_tag=""):
        if not getattr(self, "debug_image", False):
            return "", "debug_image_disabled"
        save_dir = getattr(self, "image_save_dir", None)
        if not save_dir:
            return "", "missing_image_save_dir"

        info = self._extract_subgoal_flat_tokens_info(token_seq)
        if info is None:
            return "", "missing_subgoal_image"
        flat = info["flat"]
        if flat is None or flat.numel() < 625:
            return "", "missing_subgoal_image"

        kind = str(info.get("kind", "") or "")
        is_approx = kind.startswith("approx_")
        status = f"saved_{kind}_source_{info.get('source', 'unknown')}"
        if is_approx:
            status = f"{status}_valid_{int(info.get('valid_count', 0) or 0)}"

        core_flat = flat[:625]
        tokenizer_device = next(self.image_tokenizer.parameters()).device
        image_tokens = core_flat.view(-1, 25, 25).to(tokenizer_device)
        with torch.no_grad():
            recon = self.image_tokenizer.decode(image_tokens)
        recon_images = self.image_processor.postprocess(recon)["pixel_values"]
        if len(recon_images) == 0:
            return "", "missing_postprocess_output"

        os.makedirs(save_dir, exist_ok=True)
        stem = self._format_subgoal_stem(stage_tag=stage_tag)
        filename = f"{stem}_approx.jpg" if is_approx else f"{stem}.jpg"
        out_path = os.path.join(save_dir, filename)
        recon_images[0].save(out_path)
        return out_path, status

    def _save_debug_wrist_subgoal(self, token_seq, stage_tag=""):
        if not getattr(self, "debug_image", False):
            return ""
        save_dir = getattr(self, "image_save_dir", None)
        if not save_dir:
            return ""

        wrist_image = self._decode_subgoal_wrist_image(token_seq)
        if wrist_image is None:
            return ""

        os.makedirs(save_dir, exist_ok=True)
        stem = self._format_subgoal_stem(stage_tag=stage_tag)
        out_path = os.path.join(save_dir, f"{stem}_wrist.jpg")
        wrist_image.save(out_path)
        return out_path

    def _save_subgoal_token_ids(self, token_seq, stage_tag=""):
        save_dir = getattr(self, "image_save_dir", None)
        if not save_dir:
            return ""
        info = self._extract_subgoal_flat_tokens_info(token_seq)
        if info is None:
            return ""
        flat = info.get("flat", None)
        if flat is None or int(flat.numel()) <= 0:
            return ""
        os.makedirs(save_dir, exist_ok=True)
        stem = self._format_subgoal_stem(stage_tag=stage_tag)
        out_path = os.path.join(save_dir, f"{stem}_token_ids.npz")
        full_image_sequence_token_ids = (
            np.asarray(token_seq.detach().reshape(-1).cpu(), dtype=np.int32).reshape(-1)
            if token_seq is not None
            else np.empty((0,), dtype=np.int32)
        )
        subgoal_token_ids = np.asarray(flat[:625].detach().cpu(), dtype=np.int32).reshape(-1)
        seg = self._extract_subgoal_segment_info(token_seq)
        view_tokens = self._extract_subgoal_view_tokens(token_seq)
        main_view = view_tokens.get("main", None)
        wrist_view = view_tokens.get("wrist", None)
        combined_view = view_tokens.get("combined", None)
        combined_visual_token_ids = (
            np.asarray(combined_view.detach().cpu(), dtype=np.int32).reshape(-1)
            if combined_view is not None and int(combined_view.numel()) > 0
            else subgoal_token_ids.copy()
        )
        wrist_subgoal_token_ids = (
            np.asarray(wrist_view.detach().cpu(), dtype=np.int32).reshape(-1)
            if wrist_view is not None and int(wrist_view.numel()) > 0
            else np.empty((0,), dtype=np.int32)
        )
        segment_visual_block_lengths = np.empty((0,), dtype=np.int32)
        segment_start = -1
        segment_end = -1
        segment_token_count = 0
        if seg is not None:
            segment_start = int(seg.get("start", -1))
            segment_end = int(seg.get("end", -1))
            segment_token_count = int(seg["tokens_raw"].numel())
            segment_blocks = self._extract_visual_token_blocks(seg["tokens_raw"])
            if segment_blocks:
                segment_visual_block_lengths = np.asarray(
                    [int(block.numel()) for block in segment_blocks],
                    dtype=np.int32,
                )
        np.savez_compressed(
            out_path,
            full_image_sequence_token_ids=full_image_sequence_token_ids,
            subgoal_token_ids=subgoal_token_ids,
            visual_token_ids=subgoal_token_ids,
            combined_visual_token_ids=combined_visual_token_ids,
            wrist_subgoal_token_ids=wrist_subgoal_token_ids,
            full_image_sequence_count=np.asarray([int(full_image_sequence_token_ids.size)], dtype=np.int32),
            valid_token_count=np.asarray([int(info.get("valid_count", 0) or 0)], dtype=np.int32),
            combined_visual_token_count=np.asarray([int(combined_visual_token_ids.size)], dtype=np.int32),
            wrist_subgoal_token_count=np.asarray([int(wrist_subgoal_token_ids.size)], dtype=np.int32),
            main_view_token_count=np.asarray([0 if main_view is None else int(main_view.numel())], dtype=np.int32),
            segment_start=np.asarray([segment_start], dtype=np.int32),
            segment_end=np.asarray([segment_end], dtype=np.int32),
            segment_token_count=np.asarray([segment_token_count], dtype=np.int32),
            segment_visual_block_lengths=segment_visual_block_lengths,
            segment_source_mode=np.asarray([str(seg.get("source_mode", "")) if seg is not None else ""], dtype=object),
            source=np.asarray([str(info.get("source", "unknown"))], dtype=object),
            kind=np.asarray([str(info.get("kind", ""))], dtype=object),
        )
        return out_path

    def _expand_legacy_visual_tokens_to_full_sequence(self, visual_ids, expected_len, source_seq, dtype, device):
        if source_seq is None:
            return None
        src = source_seq
        if isinstance(src, np.ndarray):
            src = torch.as_tensor(src, dtype=dtype, device=device)
        elif not isinstance(src, torch.Tensor):
            return None
        if src.ndim == 1:
            src = src.view(1, -1)
        if src.ndim != 2 or src.shape[0] <= 0:
            return None

        if int(src.shape[1]) < int(expected_len):
            return None
        if int(src.shape[1]) > int(expected_len):
            src = src[:, : int(expected_len)]

        visual_positions = torch.where(
            (src[0] >= int(self.bov_token_id)) & (src[0] <= int(self.eov_token_id))
        )[0]
        if int(visual_positions.numel()) <= 0:
            return None

        visual_ids_t = torch.as_tensor(visual_ids, device=device, dtype=dtype).reshape(-1)
        if int(visual_ids_t.numel()) <= 0:
            return None
        if bool(torch.all(visual_ids_t < int(self.bov_token_id)).item()):
            visual_ids_t = visual_ids_t + int(self.bov_token_id)

        full_ids = src[0].to(device=device, dtype=dtype).clone()
        fill_len = min(int(visual_positions.numel()), int(visual_ids_t.numel()))
        if fill_len <= 0:
            return None
        full_ids[visual_positions[:fill_len]] = visual_ids_t[:fill_len]
        return full_ids.view(1, -1)

    def _extract_visual_position_blocks(self, token_seq):
        if token_seq is None:
            return []
        if isinstance(token_seq, np.ndarray):
            t = torch.as_tensor(token_seq)
        elif isinstance(token_seq, torch.Tensor):
            t = token_seq.detach()
        else:
            return []
        t = t.reshape(-1)
        valid_positions = torch.where(
            (t >= int(self.bov_token_id)) & (t <= int(self.eov_token_id))
        )[0]
        if int(valid_positions.numel()) <= 0:
            return []
        blocks = []
        start = 0
        prev = int(valid_positions[0].item())
        for idx in range(1, int(valid_positions.numel())):
            cur = int(valid_positions[idx].item())
            if cur != prev + 1:
                blocks.append(valid_positions[start:idx])
                start = idx
            prev = cur
        blocks.append(valid_positions[start:])
        return blocks

    def _inject_fixed_wrist_subgoal_into_1stage_input(self, source_seq, input_ids_gen):
        fixed_ids = getattr(self, "current_fixed_wrist_subgoal_token_ids", None)
        if fixed_ids is None or input_ids_gen is None or source_seq is None:
            return input_ids_gen, False

        src = source_seq
        if isinstance(src, np.ndarray):
            src = torch.as_tensor(src, dtype=input_ids_gen.dtype, device=input_ids_gen.device)
        elif isinstance(src, torch.Tensor):
            src = src.to(device=input_ids_gen.device, dtype=input_ids_gen.dtype)
        else:
            return input_ids_gen, False

        if src.ndim == 1:
            src = src.view(1, -1)
        if src.ndim != 2:
            return input_ids_gen, False

        expected_len = int(src.shape[1]) - 1
        if expected_len <= 0 or int(input_ids_gen.shape[1]) < expected_len:
            return input_ids_gen, False

        source_slice = src[:, :expected_len]
        position_blocks = self._extract_visual_position_blocks(source_slice)
        if not position_blocks:
            return input_ids_gen, False

        main_side = self._expected_main_token_side()
        wrist_side = self._expected_wrist_token_side()
        main_count = int(main_side * main_side)
        wrist_count = int(wrist_side * wrist_side)

        if len(position_blocks) >= 2:
            order = sorted(range(len(position_blocks)), key=lambda idx: int(position_blocks[idx].numel()), reverse=True)
            wrist_positions = position_blocks[order[1]]
        else:
            block = position_blocks[0]
            if int(block.numel()) <= main_count:
                return input_ids_gen, False
            wrist_positions = block[main_count : main_count + wrist_count]

        if int(wrist_positions.numel()) <= 0:
            return input_ids_gen, False

        wrist_ids = np.asarray(fixed_ids, dtype=np.int64).reshape(-1)
        if wrist_ids.size <= 0:
            return input_ids_gen, False
        wrist_ids_t = torch.as_tensor(wrist_ids, device=input_ids_gen.device, dtype=input_ids_gen.dtype).reshape(-1)
        if bool(torch.all(wrist_ids_t < int(self.bov_token_id)).item()):
            wrist_ids_t = wrist_ids_t + int(self.bov_token_id)

        fill_len = min(int(wrist_positions.numel()), int(wrist_ids_t.numel()))
        if fill_len <= 0:
            return input_ids_gen, False

        patched = input_ids_gen.clone()
        patched[0, wrist_positions[:fill_len]] = wrist_ids_t[:fill_len]
        return patched, True

    def _get_fixed_visual_token_ids_tensor(self, expected_len, dtype, device, source_seq=None):
        fixed_ids = getattr(self, "current_fixed_subgoal_token_ids", None)
        if fixed_ids is None:
            fixed_ids = getattr(self, "current_fixed_visual_token_ids", None)
        if fixed_ids is None:
            return None
        arr = np.asarray(fixed_ids, dtype=np.int64).reshape(-1)
        if expected_len > 0 and arr.size != int(expected_len):
            if 0 < arr.size < int(expected_len):
                expanded = self._expand_legacy_visual_tokens_to_full_sequence(
                    visual_ids=arr,
                    expected_len=expected_len,
                    source_seq=source_seq,
                    dtype=dtype,
                    device=device,
                )
                if expanded is not None:
                    return expanded
                raise ValueError(
                    f"Fixed subgoal token length mismatch: expected {int(expected_len)}, got {int(arr.size)}"
                )
            raise ValueError(
                f"Fixed visual token length mismatch: expected {int(expected_len)}, got {int(arr.size)}"
            )
        return torch.as_tensor(arr, device=device, dtype=dtype).view(1, -1)

    def _inject_fixed_subgoal_into_1stage_input(self, source_seq, input_ids_gen, mask_token_id):
        if input_ids_gen is None or source_seq is None:
            return input_ids_gen, False

        src = source_seq
        if isinstance(src, np.ndarray):
            src = torch.as_tensor(src, dtype=input_ids_gen.dtype, device=input_ids_gen.device)
        elif isinstance(src, torch.Tensor):
            src = src.to(device=input_ids_gen.device, dtype=input_ids_gen.dtype)
        else:
            return input_ids_gen, False

        if src.ndim == 1:
            src = src.view(1, -1)
        if src.ndim != 2:
            return input_ids_gen, False

        source_len = int(src.shape[1])
        if source_len <= 1 or int(input_ids_gen.shape[1]) < source_len:
            return input_ids_gen, False

        fixed_image_seq = self._get_fixed_visual_token_ids_tensor(
            expected_len=source_len - 1,
            dtype=input_ids_gen.dtype,
            device=input_ids_gen.device,
            source_seq=src,
        )
        if fixed_image_seq is None:
            wrist_patched, wrist_reused = self._inject_fixed_wrist_subgoal_into_1stage_input(
                source_seq=source_seq,
                input_ids_gen=input_ids_gen,
            )
            return wrist_patched, bool(wrist_reused)

        patched = input_ids_gen.clone()
        patched[:, : source_len - 1] = fixed_image_seq[:, : source_len - 1]
        injected = patched[:, : source_len - 1]
        fallback = src[:, : source_len - 1]
        bad = injected == int(mask_token_id)
        if torch.any(bad):
            patched[:, : source_len - 1] = torch.where(bad, fallback, injected)
        wrist_patched, wrist_reused = self._inject_fixed_wrist_subgoal_into_1stage_input(
            source_seq=source_seq,
            input_ids_gen=patched,
        )
        if wrist_reused:
            return wrist_patched, True
        return patched, True

    def _reuse_fixed_subgoal_artifacts(self):
        self.last_subgoal_index = getattr(self, "current_fixed_subgoal_index", None)
        self.last_subgoal_image_path = str(getattr(self, "current_fixed_subgoal_image_path", "") or "")
        self.last_subgoal_wrist_image_path = str(getattr(self, "current_fixed_subgoal_wrist_image_path", "") or "")
        self.last_subgoal_prob_path = ""
        self.last_subgoal_token_ids_path = str(getattr(self, "current_fixed_subgoal_token_ids_path", "") or "")
        self.last_subgoal_token_count = int(getattr(self, "current_fixed_subgoal_token_count", 0) or 0)
        self.last_subgoal_save_status = "reused_fixed_visual_tokens"

    def _record_subgoal_artifacts(self, token_seq, stage_tag=""):
        self.last_subgoal_index = int(getattr(self, "count", 0))
        self.last_subgoal_image_path = ""
        self.last_subgoal_wrist_image_path = ""
        self.last_subgoal_prob_path = ""
        self.last_subgoal_token_ids_path = ""
        self.last_subgoal_save_status = ""
        info = self._extract_subgoal_flat_tokens_info(token_seq)
        self.last_subgoal_token_count = int(info.get("valid_count", 0) if info is not None else 0)
        try:
            self.last_subgoal_token_ids_path = self._save_subgoal_token_ids(token_seq, stage_tag=stage_tag)
        except Exception as e:
            self.last_subgoal_token_ids_path = ""
            logger.warning(f"save subgoal token ids failed: {e}")
        try:
            self.last_subgoal_image_path, self.last_subgoal_save_status = self._save_debug_subgoal(token_seq, stage_tag=stage_tag)
        except Exception as e:
            self.last_subgoal_save_status = f"save_debug_subgoal_exception:{e}"
            logger.warning(f"save subgoal image failed: {e}")
        try:
            self.last_subgoal_wrist_image_path = self._save_debug_wrist_subgoal(token_seq, stage_tag=stage_tag)
        except Exception as e:
            self.last_subgoal_wrist_image_path = ""
            logger.warning(f"save wrist subgoal image failed: {e}")
        self.count += 1

    def step(self, image, goal):
        input_dict = dict()
        
        image_code, gripper_code = self.preprocess(image)

        prompt,neg_prompt = goal,""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')
        # print("self.video_mode",self.video_mode)
        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
        
        if self.video_mode:
            self.add_image(pos_inputs)
            
            # 获取历史图像和动作
            history = self.get_history()
            action_history = self.get_action_history()

            # 初始化输入ID、token类型ID和attention mask
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                img_input_ids = history[i]['input_ids']
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                
                # 对应的动作
                if i < len(action_history):
                    act_input_ids = action_history[i]
                    
                    # 动作的token_type_ids和attention_mask分别填充为全0和全1
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # 拼接所有的input_ids、token_type_ids和attention_mask
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1
            allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            # print("final_inputs.input_ids:",final_inputs.input_ids)
            with torch.no_grad():
                outputs = self.model.generate(
                    final_inputs.input_ids.to(self.device),
                    self.GENERATION_CONFIG,
                    max_new_tokens=80,
                    logits_processor=[action_id_processor],
                    attention_mask=final_inputs.attention_mask.to(self.device),
                )
            # omit the eoa token
            orig_outputs = outputs[:, final_inputs.input_ids.shape[-1]:]
            outputs = outputs[:, final_inputs.input_ids.shape[-1]:-1]
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )
            action = action_outputs[0]
            # print("action:",action)
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

        else:
            pass
        
        # unnormalize action
        action = self.unormalize_action(action)
        # print("action:",action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)

        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
        
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action(self, action):
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action


class EmuVLAModel_i_ia_dis(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,window_size=1,fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",**kwargs):
        super().__init__(emu_hub,vq_hub,vision_hub,device,fast_path)
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        # self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("denoise_steps",72)
        self.inference_time=[]
        self.debug_image=kwargs.get("debug_image",False)
        self.subgoal_extract_mode=kwargs.get("subgoal_extract_mode","boundary_repair")
        self.debug_score=kwargs.get("debug_score",False)
        # self.debug_score=True
        # self.debug_image=True
        self.count=0
        self.use_norm_single=kwargs.get("use_norm_single",False)
        self.max_action_len=kwargs.get("max_action_len",70)
        self.max_new_tokens=kwargs.get("max_new_tokens",747+self.max_action_len)
        self.img_size=kwargs.get("img_size",(200,200))
        self.wrist_img_size=kwargs.get("wrist_img_size",(80,80))
        self.action_decay_rate=kwargs.get("action_decay_rate",None)
        self.mask_token_id=151848
        # self.action_decay_rate=0.75
        logger.info(f"self.window_size:{self.window_size}")
        logger.info(f"self.predict_action_frames:{self.predict_action_frames}")
        logger.info(f"self.max_new_tokens:{self.max_new_tokens}")
        logger.info(f"self.steps:{self.steps}")
        logger.info(f"self.action_decay_rate:{self.action_decay_rate}")
        logger.info(f"use video_mode:{self.video_mode}")
        logger.info(f"use_norm_single:{self.use_norm_single}")
        logger.info(f"max_action_len:{self.max_action_len}")
        logger.info(f"img_size:{self.img_size}")
        logger.info(f"wrist_img_size:{self.wrist_img_size}")
        logger.info(f"fast_path:{self.fast_path}")


    def step(self, image, goal):
        """Step function."""
        score_all=[]
        # preprocess observation
        image_code, gripper_code = self.preprocess(image,self.img_size,self.wrist_img_size)
        
        prompt,neg_prompt = goal,""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
        
        if self.video_mode:
            # print("use video_mode")
            self.add_image(pos_inputs)
            
            #
            history = self.get_history()
            action_history = self.get_action_history()

            #
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                # print("len(history):",len(history))
                img_input_ids = history[i]['input_ids']#
                # print("img_input_ids.shape:", img_input_ids.shape)
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0 :#i2ia 
                    img_input_ids=img_input_ids[:,:-1]
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                
                # 对应的动作
                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    # print("len(action_history):",len(action_history))
                    # print("action_history[i-1]:",action_history[i-1])
                    act_input_ids = action_history[i-1]
                    # 
                    act_input_ids = torch.cat([act_input_ids, torch.full((1, self.max_action_len-1 - act_input_ids.shape[1]), self.mask_token_id, dtype=act_input_ids.dtype, device=act_input_ids.device)], dim=1)
                    # 
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            # all_input_ids.append(img_input_ids)
            # all_token_type_ids.append(img_token_type_ids)
            # all_attention_mask.append(img_attention_mask)
            # 
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            # print("final_inputs['input_ids']:", final_inputs['input_ids'])
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1#150618->151642
            # allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            # allowed_image_token_ids = list(range(self.tokenizer.pad_token_id+1 , self.tokenizer.pad_token_id+1 + 32768))+\
            # [self.boi_token_id,self.eoi_token_id,self.img_token_id,self.eof_token_id]+\
            # [16, 9, 15,17, 20]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [9, 15, 16,17,18,19 ,20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            # mask_schedule = get_mask_chedule("linear")
            temperature=1
            seq_len=self.max_new_tokens
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            input_ids_gen = make_mask(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=self.max_action_len).to(self.device)
            input_ids_gen, reused_fixed_subgoal = self._inject_fixed_subgoal_into_1stage_input(
                history[0]['input_ids'],
                input_ids_gen,
                mask_token_id,
            )
            # print("input_ids.shape:",final_inputs['input_ids'].shape)
            # print("input_ids_gen.shape:",input_ids_gen.shape)
            input_ids=final_inputs['input_ids'].to(self.device)
            # print("input_ids:",input_ids)
            input_ids=torch.cat([input_ids,input_ids_gen],dim=1).to(self.device)
            # print("input_ids.shape:",input_ids.shape)
            # print("input_ids_gen:",input_ids_gen)

            generator = torch.Generator(device=self.device).manual_seed(42)

            noise_schedule = mask_schedule
            
            with torch.no_grad():
            
                    # print("not use vllm")
                    # print("final_inputs.input_ids:", final_inputs.input_ids)
                    # print("final_inputs.attention_mask:", final_inputs.attention_mask)
                    #记录时间 
                start = time.perf_counter()
                total_steps=self.steps
                # eoa_index=None
                for step in range(total_steps):
                    ratio = 1.0 * (step + 1) / total_steps
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        # uncond_input_ids,
                        # uncond_prefix, 
                        None, 
                        # config,
                        generator, 
                        ratio, 
                        mask_token_id, 
                        noise_schedule, 
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        allowed_image_token_ids,    
                        self.max_action_len,
                        self.action_decay_rate,
                        )
                    # score_all.append(mean_all)
                outputs = sampled_ids#
                # print("outputs:",outputs)
        
                end = time.perf_counter()
                elapsed = end - start
                # print("converge_step:", outputs["converge_step"])

                # outputs = outputs["output_token_ids"]#
                    # print("outputs.shape:", outputs.shape)
                speed = (outputs.shape[-1])/elapsed
                print("speed:", speed)#token/s
                self.inference_time.append(speed)

                if reused_fixed_subgoal:
                    self._reuse_fixed_subgoal_artifacts()
                else:
                    self._record_subgoal_artifacts(outputs, stage_tag="")
  
           
            # if self.debug_image:
            #     img_index=torch.where(outputs==torch.tensor(self.img_token_id,dtype=outputs.dtype))
            #     eof_index=torch.where(outputs==torch.tensor(self.eof_token_id,dtype=outputs.dtype))
            #     image_1=outputs[:,img_index[1][0]+1:eof_index[1][0]]-self.bov_token_id
            #     # image_2=outputs[:,img_index[1][1]+1:eof_index[1][1]]-self.bov_token_id
            #     # print("image_1:",image_1)
            #     # print("image_2:",image_2)
            #     image_1=image_1.view(-1, 25,25)
            #     recon = self.image_tokenizer.decode(image_1)
            #     # image_2_text = self.image_tokenizer.decode(image_2)
            #     # recon = recon.view(-1, 25,25)
            #     recon_images = self.image_processor.postprocess(recon)["pixel_values"]
            #     for idx, im in enumerate(recon_images):
            #         im.save(f"./log/image_dis/image_dis_{self.count:03d}.jpg")
            #         self.count+=1
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,
            # print("boa_index:", boa_index)
            # print("eoa_index:", eoa_index)
            # print("outputs:", outputs)
            # print("outputs.shape:", outputs.shape)
            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                orig_outputs=outputs.clone()
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]#保留 eoa 去掉boa，因为图像token结束自带一个boa
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
                # orig_outputs=orig_outputs[:,boa_index[1][0]+1:]#保留 eoa
                # 创建一个（1，10，7）的numpy，值为0
                # action_tensor = np.zeros((1,10,7),dtype=np.float32)
                # action_token_ids = self.action_tokenizer(action_tensor)
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)
            
            # if outputs.shape[-1] > 70:
            #     print("outputs:", outputs)
            # print("outputs:", outputs)
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = action_outputs[0]
            # if torch.all(action == 0): 
            #     action_tensor = np.zeros((1,10,7),dtype=np.float32)
            #     action_token_ids = self.action_tokenizer(action_tensor)
            #     orig_outputs = torch.cat(
            #         [torch.as_tensor(action_token_ids,dtype=orig_outputs.dtype),
            #           torch.tensor(self.eoa_token_id,dtype=orig_outputs.dtype).view(1,1)], 
            #           dim=1)

            # print("action:", action)
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

          # unnormalize action
        if self.use_norm_single:
            action = self.unormalize_action_libero10(action)
        else:
            action = self.unormalize_action(action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)
        # print("action:",action)
        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
        # 绘制score_all
        # if self.debug_score:
        #     # score_all=score_all.detach().cpu().numpy()
        #     score_all = torch.stack(score_all).detach().cpu().numpy()
        #     # print("score_all.shape:",score_all.shape)
        #     plt.plot(score_all)
        #     # plt.savefig(f"./log/score/score_all_{self.count:03d}.png")
        #     plt.savefig(f"./log/score/score_all.png")
        #     self.count+=1
        #     plt.close()
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action_libero10(self, action):

        ##libero10
        # logger.info("use libero10 norm")
        action_high = np.array([
            0.7713750600814819,
            0.8463749885559082,
            0.9371249675750732,
            0.13917870819568634,
            0.15953123569488525,
            0.32450997829437256,
            0.9995999336242676
        ])
        action_low = np.array([
            -0.6348749995231628,
            -0.7743749618530273,
            -0.7634999752044678,
            -0.09760086238384247,
            -0.14903677999973297,
            -0.2743905186653137,
            -1.0
        ])
        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    def unormalize_action(self, action):
        ##libero all
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])

        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    
    
    
def mask_by_random_topk(mask_len, probs, temperature=1.0, generator=None):
    confidence = log(probs) + temperature * gumbel_noise(probs, generator=generator)
    sorted_confidence = torch.sort(confidence, dim=-1).values
    # print("sorted_confidence[,-10:]:",sorted_confidence[:,-10:])
    cut_off = torch.gather(sorted_confidence, 1, mask_len.long())
    masking = confidence < cut_off
    return masking

def denoise(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=747+70, 
    temperature=1,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    max_action_len=70,
    action_decay_rate=None,

    ):

    eoa_index=None
    eoa_index_tuple=torch.where(input_ids_gen==151845)
    if len(eoa_index_tuple[1])>0:
        # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
        eoa_index=eoa_index_tuple[1][0]
        # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
        input_ids[:,-seq_len+eoa_index+1:]=mask_token_id
        

    logits = forward(model, input_ids, attention_mask=attention_mask)
    logits = logits[:, -(seq_len + 1):-1, :]
    # print("logits.shape:", logits.shape)
    if allowed_action_token_ids is not None:
        mask = torch.full_like(logits[:,-max_action_len:,:], float('-inf'))
        allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_action_token_ids_tensor]=0
        logits[:,-max_action_len:,:] += mask
    if allowed_image_token_ids is not None:
        mask = torch.full_like(logits[:,:-max_action_len,:], float('-inf'))
        allowed_image_token_ids_tensor = torch.tensor(allowed_image_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_image_token_ids_tensor]=0
        logits[:,:-max_action_len,:] += mask
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])#挑选每个位置概率最大的下标

    unknown_map = input_ids_gen == mask_token_id
    # if action_decay_rate and ratio<action_decay_rate:
        # print(f"ratio:{ratio} action_decay_rate:{action_decay_rate}")
        # unknown_map[:,-max_action_len:]=False

    # print("eoa_index:",eoa_index)
    # if eoa_index is not None:
    #     # print("unknown_map.shape:",unknown_map.shape)
    #     # print("before unknown_map:",unknown_map)
    #     unknown_map[:,eoa_index+1:]=False
    #     # print("after unknown_map:",unknown_map)
    # print("eoa_index:",eoa_index)
    # print(f"ration:{ratio*72} unknown_map:{unknown_map[:,-70:]}")
    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]#提取预测下标对应的概率
    selected_probs = selected_probs.squeeze(-1)#[B, T]#去掉最后一维
    # score = selected_probs[unknown_map].sort().values[-10:]
    # print("score:",score)
    # num = unknown_map.sum()
    # print("num:",num)
    # mean_all = (selected_probs * unknown_map).sum() / num.clamp_min(1)
    # print("mean_all:",mean_all)

    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)
    unknown_map = input_ids_gen == mask_token_id
    if action_decay_rate and ratio<action_decay_rate:
        # print(f"ratio:{ratio} action_decay_rate:{action_decay_rate}")
        selected_probs[:,-max_action_len+1:]=-100#抑制动作生成

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

    return input_ids, input_ids_gen, temperature, sampled_ids


def denoise_image(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=747, 
    temperature=1,
    allowed_action_token_ids=None,
    allowed_image_token_ids=None,
    # eoa_index=None,
    ):
    


    logits = forward(model, input_ids, attention_mask=attention_mask)
    logits = logits[:, -(seq_len + 1):-1, :]
    # print("logits.shape:", logits.shape)
    # if allowed_action_token_ids is not None:
    #     mask = torch.full_like(logits[:,-1:,:], float('-inf'))
    #     allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
    #     mask[:,:,allowed_action_token_ids_tensor]=0
    #     logits[:,-1:,:] += mask
    if allowed_image_token_ids is not None:
        mask = torch.full_like(logits[:,:,:], float('-inf'))
        allowed_image_token_ids_tensor = torch.tensor(allowed_image_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_image_token_ids_tensor]=0
        logits[:,:,:] += mask
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

    unknown_map = input_ids_gen == mask_token_id

    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
    selected_probs = selected_probs.squeeze(-1)#[B, T]
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)
    return input_ids, input_ids_gen, temperature, sampled_ids

def denoise_action(
    model, 
    input_ids,
    input_ids_gen, 
    # uncond_input_ids, 
    # uncond_prefix, 
    attention_mask, 
    # config, 
    generator, 
    ratio, 
    mask_token_id, 
    noise_schedule, 
    seq_len=70, 
    temperature=1,
    allowed_action_token_ids=None,

    # eoa_index=None,
    ):
   
    eoa_index=None
    eoa_index_tuple=torch.where(input_ids_gen==151845)
    if len(eoa_index_tuple[1])>0:
        # input_ids_gen[:,eoa_index_tuple[1][0]+1:]=mask_token_id
        eoa_index=eoa_index_tuple[1][0]
        # print("-seq_len+eoa_index+1:",-seq_len+eoa_index+1)
        input_ids[:,-seq_len+eoa_index+1:]=mask_token_id
        

    logits = forward(model, input_ids, attention_mask=attention_mask)
    logits = logits[:, -(seq_len + 1):-1, :]
    # print("logits.shape:", logits.shape)
    if allowed_action_token_ids is not None:
        mask = torch.full_like(logits, float('-inf'))
        allowed_action_token_ids_tensor = torch.tensor(allowed_action_token_ids, device=logits.device)  # (vocab_size, )
        mask[:,:,allowed_action_token_ids_tensor]=0
        logits += mask
    
    probs = logits.softmax(dim=-1)
    sampled = probs.reshape(-1, logits.size(-1))#(b*seq,vocabsize)
    top_k=None
    if top_k is not None:
        topk_probs, topk_indices = torch.topk(sampled, top_k, dim=-1)#[B*T, k]
        topk_probs /= topk_probs.sum(dim=-1, keepdim=True)
        sampled_ids = torch.multinomial(topk_probs, 1, generator=generator)[:, 0]#[B*seq_len] 内部下标
        sampled_ids = topk_indices.gather(-1, sampled_ids.view(-1, 1)).view(*logits.shape[:-1])#[B, T]

    else:
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])

    unknown_map = input_ids_gen == mask_token_id
    # print("eoa_index:",eoa_index)
    if eoa_index is not None:

        unknown_map[:,eoa_index+1:]=False

    sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_gen)

    mask_ratio = noise_schedule(torch.tensor(ratio))
    selected_probs = torch.gather(probs, -1, sampled_ids.long()[..., None])#[B, T, 1]
    selected_probs = selected_probs.squeeze(-1)#[B, T]
    selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)

    mask_len = (seq_len * mask_ratio).floor().unsqueeze(0).to(logits.device)#(1,1)
    mask_len = torch.max(
        torch.tensor([1], device=logits.device), torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    )#(B,1) 1<=masklen<=unkonm_map-1
    temperature = temperature * (1.0 - ratio)
    masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)

    input_ids[:, -seq_len:] = torch.where(masking, mask_token_id,sampled_ids )
    input_ids_gen = torch.where(masking, mask_token_id, sampled_ids)

    return input_ids, input_ids_gen, temperature, sampled_ids

def forward(
    model,
    input_ids,
    input_embeddings=None,
    attention_mask=None,
    labels=None,
    label_smoothing=0.0,
    config=None,
    labels_mask_text=None,
    labels_mask_image=None,
    **kwargs,
):
    if attention_mask is not None:
        attention_mask = attention_mask.to(dtype=model.dtype)
    # if input_embeddings is None:
    #     logits = model.showo(input_ids=input_ids, attention_mask=attention_mask)['logits']
    # else:
    #     logits = model.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask)['logits']
    dict=model(input_ids=input_ids, attention_mask=attention_mask)
    logits=dict['logits']
    past=dict['past_key_values']

    if labels is not None:
        raise NotImplementedError

    return logits

def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))

def gumbel_noise(t, generator=None):
    noise = torch.zeros_like(t).uniform_(0, 1, generator=generator)
    return -log(-log(noise))
def make_mask_image(input_ids, mask_token_id,mask_begin=151852,mask_end=151853):
    is_boi =(input_ids == mask_begin)
    is_eoi=(input_ids == mask_end)
    starts_cum = torch.cumsum(is_boi, dim=1)
    ends_cum   = torch.cumsum(is_eoi, dim=1)
    is_mask=(starts_cum-ends_cum>0) & (~is_boi) & (~is_eoi)
    mask_inputs=torch.full_like(input_ids,mask_token_id)
    mask_inputs=torch.where(is_mask,mask_inputs,input_ids)
    mask_inputs=mask_inputs[:,:-1]
    return mask_inputs
def make_mask_action(mask_token_id,new_action_len=70):
    mask_action=torch.full((1, new_action_len),mask_token_id)
    mask_action[:,0]=151844
    return mask_action

def make_mask(input_ids, mask_token_id,mask_begin=151852,mask_end=151853,new_action_len=70):
    is_boi =(input_ids == mask_begin)
    # print("is_boi:",~is_boi)
    is_eoi=(input_ids == mask_end)
    # is_boa=(input_ids == 151844)
    starts_cum = torch.cumsum(is_boi, dim=1)
    ends_cum   = torch.cumsum(is_eoi, dim=1)
    is_mask=(starts_cum-ends_cum>0) & (~is_boi) & (~is_eoi) 
    # print("is_mask:",is_mask)
    mask_inputs=torch.full_like(input_ids,mask_token_id)
    mask_inputs=torch.where(is_mask,mask_inputs,input_ids)
    mask_action=torch.full((1, new_action_len-1),mask_token_id)
    mask_inputs=torch.cat([mask_inputs,mask_action],dim=1)
    # print("mask_inputs:",mask_inputs)
    return mask_inputs

class EmuVLAModel_i_ia_dis_2stage(EmuVLAModel):
    def __init__(self,emu_hub,vq_hub,vision_hub,device,window_size=1,fast_path="/data/user/wsong890/user68/project/UniVLA/pretrain/fast",**kwargs):
        super().__init__(emu_hub,vq_hub,vision_hub,device,fast_path)
        self.window_size=window_size
        
        torch.set_printoptions(threshold=2000)
        self.vision_queue = Queue(maxsize=self.window_size)  
        self.vision_gripper_queue = Queue(maxsize=self.window_size)
        self.action_queue = Queue(maxsize=self.window_size - 1)
        # self.use_mutil_maxnewtokens=use_mutil_maxnewtokens
        self.max_new_tokens=kwargs.get("max_new_tokens",747+70)
        self.predict_action_frames=kwargs.get("action_chunk",10)
        self.steps=kwargs.get("denoise_steps",72)
        self.inference_time=[]
        self.debug_image=kwargs.get("debug_image",False)
        self.subgoal_extract_mode=kwargs.get("subgoal_extract_mode","boundary_repair")
        self.debug_score=kwargs.get("debug_score",False)
        # self.debug_score=True
        # self.debug_image=True
        self.count=0
        self.use_norm_single=kwargs.get("use_norm_single",False)
        self.max_action_len=kwargs.get("max_action_len",70)
        self.img_size=kwargs.get("img_size",(200,200))
        self.wrist_img_size=kwargs.get("wrist_img_size",(80,80))
        self.action_steps=kwargs.get("action_steps",24)
        self.image_steps=kwargs.get("image_steps",64)
        logger.info(f"self.window_size:{self.window_size}")
        logger.info(f"self.predict_action_frames:{self.predict_action_frames}")
        logger.info(f"self.max_new_tokens:{self.max_new_tokens}")
        logger.info(f"self.steps:{self.steps}")
        logger.info(f"use video_mode:{self.video_mode}")
        logger.info(f"use_norm_single:{self.use_norm_single}")
        logger.info(f"max_action_len:{self.max_action_len}")
        logger.info(f"img_size:{self.img_size}")
        logger.info(f"wrist_img_size:{self.wrist_img_size}")
        logger.info(f"fast_path:{self.fast_path}")
        logger.info(f"action_steps:{self.action_steps}")
        logger.info(f"image_steps:{self.image_steps}")
    def step(self, image, goal):
        """Step function."""
        score_all=[]
        # preprocess observation
        image_code, gripper_code = self.preprocess(image,self.img_size,self.wrist_img_size)
        
        prompt,neg_prompt = goal,""

        video_code = image_code.unsqueeze(1)
        gripper_code = gripper_code.unsqueeze(1) if self.use_gripper else None

        text_prompt = [self.tokenizer.bos_token + prompt]
        text_tokens = self.processor.tokenizer(text_prompt)
        
        text_tokens = BatchFeature(data={**text_tokens}, tensor_type='pt')

        if self.video_mode:
            kwargs = dict(
                    mode='VLA_Video',
                    padding="longest",
                )
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **kwargs)
        else:
            pos_inputs = self.processor.video_process(text=prompt, video_tokens=video_code, gripper_tokens=gripper_code ,context_frames=self.context_frames, frames = self.predict_frames, return_tensors="pt", **self.kwargs)
        
        if self.video_mode:
            # print("use video_mode")
            self.add_image(pos_inputs)
            
            # 获取历史图像和动作
            history = self.get_history()
            action_history = self.get_action_history()

            # 初始化输入ID、token类型ID和attention mask
            all_input_ids = []
            all_token_type_ids = []
            all_attention_mask = []

            # Add text
            all_input_ids.append(text_tokens['input_ids'])
            all_token_type_ids.append(text_tokens['token_type_ids'])
            all_attention_mask.append(text_tokens['attention_mask'])

            # 遍历历史图像
            for i in range(len(history)):
                # print("len(history):",len(history))
                img_input_ids = history[i]['input_ids']#自带boa
                # print("img_input_ids.shape:", img_input_ids.shape)
                img_token_type_ids = history[i]['token_type_ids']
                img_attention_mask = history[i]['attention_mask']
                if i==0 :#i2ia 第一个i不需要添加boa_token在最后
                    img_input_ids=img_input_ids[:,:-1]
                    img_token_type_ids=img_token_type_ids[:,:-1]
                    img_attention_mask=img_attention_mask[:,:-1]

                
                # 对应的动作
                if i>0 and i < len(action_history)+1 and self.vision_queue.maxsize > 1:
                    print("len(action_history):",len(action_history))
                    # print("action_history[i-1]:",action_history[i-1])
                    act_input_ids = action_history[i-1]
                    
                    # 动作的token_type_ids和attention_mask分别填充为全0和全1
                    act_token_type_ids = torch.zeros_like(act_input_ids)
                    act_attention_mask = torch.ones_like(act_input_ids)
                    
                    # 交替添加图像和动作数据
                    all_input_ids.extend([img_input_ids, act_input_ids])
                    all_token_type_ids.extend([img_token_type_ids, act_token_type_ids])
                    all_attention_mask.extend([img_attention_mask, act_attention_mask])
                else:
                    # 若没有对应的动作，添加图像数据
                    all_input_ids.append(img_input_ids)
                    all_token_type_ids.append(img_token_type_ids)
                    all_attention_mask.append(img_attention_mask)
            concatenated_input_ids = torch.cat(all_input_ids, dim=1)
            concatenated_token_type_ids = torch.cat(all_token_type_ids, dim=1)
            concatenated_attention_mask = torch.cat(all_attention_mask, dim=1)
            
            # 更新pos_inputs
            final_inputs = pos_inputs.copy()
            final_inputs['input_ids'] = concatenated_input_ids
            # print("final_inputs['input_ids']:", final_inputs['input_ids'])
            final_inputs['token_type_ids'] = concatenated_token_type_ids
            final_inputs['attention_mask'] = concatenated_attention_mask
        else:
            final_inputs = pos_inputs

        if self.use_fast: 
            last_token_id = self.tokenizer.pad_token_id - 1#150618->151642
            # allowed_token_ids = list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            allowed_action_token_ids=list(range(last_token_id - self.action_tokenizer.vocab_size, last_token_id + 1)) + [self.eoa_token_id]
            allowed_image_token_ids = list(range(151854 , 184622))+\
            [self.img_token_id,self.eof_token_id]+\
            [9, 15, 16,17, 20]

            # action_id_processor = ActionIDConstraintLogitsProcessor(allowed_token_ids)
            mask_schedule = get_mask_chedule("cosine")
            # mask_schedule = get_mask_chedule("linear")
            temperature=1
            # seq_len=self.max_new_tokens
            uncond_input_ids = None
            mask_token_id=151848
            top_k=None
            input_ids=final_inputs['input_ids'].to(self.device)



            generator = torch.Generator(device=self.device).manual_seed(42)

            noise_schedule = mask_schedule
            
            with torch.no_grad():
                input_ids_gen = make_mask_image(history[0]['input_ids'], mask_token_id,mask_begin=151852,mask_end=151853).to(self.device)
                image_seq_len = int(input_ids_gen.shape[1])
                fixed_sampled_ids = self._get_fixed_visual_token_ids_tensor(
                    expected_len=image_seq_len,
                    dtype=input_ids_gen.dtype,
                    device=self.device,
                    source_seq=history[0]['input_ids'],
                )
                input_ids=torch.cat([input_ids,input_ids_gen],dim=1).to(self.device)
                start = time.perf_counter()
                iamge_steps=self.image_steps
                seq_len=image_seq_len
                # eoa_index=None
                sampled_ids = fixed_sampled_ids
                if sampled_ids is None:
                    for step in range(iamge_steps):
                        ratio = 1.0 * (step + 1) / iamge_steps
                        input_ids, input_ids_gen, temperature, sampled_ids = denoise_image(
                            self.model, 
                            input_ids, 
                            input_ids_gen,
                            None, 
                            generator, 
                            ratio, 
                            mask_token_id, 
                            noise_schedule, 
                            seq_len,
                            temperature,
                            allowed_action_token_ids,
                            allowed_image_token_ids,    
                            )
                input_ids[:,-seq_len:] = sampled_ids#
                image_outputs = sampled_ids.clone()
                # print("sampled_ids:",sampled_ids)
                input_ids_gen=make_mask_action(mask_token_id,new_action_len=70).to(self.device)
                input_ids=torch.cat([input_ids,input_ids_gen],dim=1).to(self.device)
                action_steps=self.action_steps
                seq_len=70
                for step in range(action_steps):
                    ratio = 1.0 * (step + 1) / action_steps
                    noise_schedule = mask_schedule
                    input_ids, input_ids_gen, temperature, sampled_ids = denoise_action(
                        self.model, 
                        input_ids, 
                        input_ids_gen,
                        None, 
                        generator, 
                        ratio, 
                        mask_token_id, 
                        noise_schedule, 
                        seq_len,
                        temperature,
                        allowed_action_token_ids,
                        )
                # print("sampled_ids.shape:",sampled_ids.shape)
                outputs=sampled_ids
                # print("outputs:",outputs)
        
                end = time.perf_counter()
                elapsed = end - start
                # print("converge_step:", outputs["converge_step"])

                # outputs = outputs["output_token_ids"]#
                    # print("outputs.shape:", outputs.shape)
                speed = (outputs.shape[-1])/elapsed
                # print("speed:", speed)#token/s
                self.inference_time.append(speed)

                if fixed_sampled_ids is not None:
                    self._reuse_fixed_subgoal_artifacts()
                else:
                    self._record_subgoal_artifacts(image_outputs, stage_tag="")
  
  
            boa_index=torch.where(outputs==torch.tensor(self.boa_token_id,dtype=outputs.dtype))#"boa_token_id": 151844,
            eoa_index=torch.where(outputs==torch.tensor(self.eoa_token_id,dtype=outputs.dtype))#"eoa_token_id": 151845,

            if len(eoa_index[1])>0:
                # print("boa_index:",boa_index)
                orig_outputs=outputs.clone()
                outputs=outputs[:,boa_index[1][0]+1:eoa_index[1][0]]
                
                orig_outputs=orig_outputs[:,boa_index[1][0]+1:eoa_index[1][0]+1]#保留 eoa 去掉boa，因为图像token结束自带一个boa
            else:
                print("find no eoa")
                outputs=outputs[:,boa_index[1][0]+1:]
     
                orig_outputs = torch.cat([outputs, torch.tensor(self.eoa_token_id,dtype=outputs.dtype,device=outputs.device).view(1,1)], dim=1)
   
            last_token_id_tensor = torch.tensor(last_token_id, dtype=outputs.dtype, device=outputs.device)
            processed_outputs = last_token_id_tensor - outputs
            action_outputs = self.action_tokenizer.decode(
                processed_outputs, time_horizon=self.predict_action_frames, action_dim=self.action_dim
            )#[1,10,7]
            action = action_outputs[0]
  
            if self.video_mode:
                self.add_action(orig_outputs.detach().cpu())

          # unnormalize action
        if self.use_norm_single:
            action = self.unormalize_action_libero10(action)
        else:
            action = self.unormalize_action(action)

        # NOTE(zbzhu): Flip the gripper action here
        # refer to https://github.com/openvla/openvla/blob/1b024f242eda833dc8e321953f25cfd5f3d2f76d/experiments/robot/libero/run_libero_eval.py#L225
        action[..., -1] = np.where(action[..., -1] > 0, 1, -1)
        # print("action:",action)
        
        if self.use_one_step:
            # only one step
            action_pred = action[0:1]
        else:
            # action chunk
            action_pred = action
 
        if self.use_cot:
            return action_pred, thought
        else:
            return action_pred
    
    def unormalize_action_libero10(self, action):

        ##libero10
        # logger.info("use libero10 norm")
        action_high = np.array([
            0.7713750600814819,
            0.8463749885559082,
            0.9371249675750732,
            0.13917870819568634,
            0.15953123569488525,
            0.32450997829437256,
            0.9995999336242676
        ])
        action_low = np.array([
            -0.6348749995231628,
            -0.7743749618530273,
            -0.7634999752044678,
            -0.09760086238384247,
            -0.14903677999973297,
            -0.2743905186653137,
            -1.0
        ])
        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
    def unormalize_action(self, action):
        ##libero all
        action_high = np.array([
            0.93712500009996,
            0.86775000009256,
            0.93712500009996,
            0.13175314309916836,
            0.19275000005139997,
            0.3353504997073735,
            0.9996000000999599
        ])
        action_low = np.array([
            -0.7046250000751599,
            -0.80100000008544,
            -0.9375000001,
            -0.11467779149968735,
            -0.16395000004372,
            -0.2240490058320433,
            -1.0000000001
        ])

        
        action = 0.5 * (action + 1) * (action_high - action_low) + action_low
        return action
