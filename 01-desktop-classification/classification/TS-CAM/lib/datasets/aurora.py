import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from lib.datasets.cub import get_transforms
import random


class AURORADataset(Dataset):
    def __init__(self, root, cfg, is_train=False, is_localize=False, default_loc_label=1):
        self.root = root
        self.cfg = cfg
        self.is_train = is_train  # 仅分类模式有效：True=分类训练，False=分类验证
        self.is_localize = is_localize  # True=定位验证（loc_images），False=分类模式（images）
        self.default_loc_label = default_loc_label  # 定位集固定标签（1类）
        self.resize_size = cfg.DATA.RESIZE_SIZE
        self.crop_size = cfg.DATA.CROP_SIZE

        # ========== 预处理函数（所有模式通用） ==========
        self.train_transform, self.onecrop_transform, self.tencrops_transform = get_transforms(cfg)
        self.test_transform = self.tencrops_transform if cfg.TEST.TEN_CROPS else self.onecrop_transform

        # ========== 1. 定位模式（loc_images）：完全独立处理（无ID关联） ==========
        if self.is_localize:
            self.img_root = os.path.join(root, 'loc_images')
            # 只取loc_images下的有效图片
            self.img_names = [f for f in os.listdir(self.img_root)
                              if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if not self.img_names:
                raise RuntimeError(f"❌ loc_images文件夹为空！路径：{self.img_root}")

            # 定位集：全1类（你确认的），无需解析分类txt，直接固定标签
            print(f"\n===== 定位验证集初始化 =====")
            print(f"loc_images图片数：{len(self.img_names)}")
            print(f"定位集固定标签：{self.default_loc_label}（1类）")
            print(f"==============================")

            # 解析定位集的bbox（如果有box.txt，直接按图片名解析，不关联ID）
            self.loc_bbox_dict = self._parse_loc_bbox(os.path.join(root, 'box.txt'))
            # 补充默认bbox（无标注则为[0,0,0,0]）
            for img_name in self.img_names:
                if img_name not in self.loc_bbox_dict:
                    print(f"警告：loc_images/{img_name} 无bbox标注，使用默认值 [0,0,0,0]")
                    self.loc_bbox_dict[img_name] = [0.0, 0.0, 0.0, 0.0]

        # ========== 2. 分类模式（images）：按ID关联分类txt ==========
        else:
            self.img_root = os.path.join(root, 'images')
            # 第一步：解析ID→图片名（仅分类模式用）
            self.id_to_imgname = self._parse_id_to_imgname(os.path.join(root, 'images.txt'))
            if not self.id_to_imgname:
                raise RuntimeError("❌ 分类模式：解析images.txt失败，无法获取ID到图片名的映射")

            # 第二步：解析分类标签（ID关联）
            self.cls_label_dict = self._parse_cls_label_by_id(os.path.join(root, 'image_class_labels.txt'))

            # 第三步：解析训练/验证划分（ID关联）
            self.split_dict = self._parse_split_by_id(os.path.join(root, 'train_test_split.txt'))

            # 第四步：筛选有效图片（存在于images文件夹+有标签+有划分标记）
            all_valid_imgs = []
            for img_name in self.id_to_imgname.values():
                img_path = os.path.join(self.img_root, img_name)
                if os.path.exists(img_path) and img_name in self.cls_label_dict and img_name in self.split_dict:
                    all_valid_imgs.append(img_name)
            if not all_valid_imgs:
                raise RuntimeError(f"❌ 分类模式：images文件夹无有效图片（无ID关联/文件不存在）")

            # 第五步：按split划分（1=训练，0=验证）
            if self.is_train:
                self.img_names = [img for img in all_valid_imgs if self.split_dict[img] == '1']
            else:
                self.img_names = [img for img in all_valid_imgs if self.split_dict[img] == '0']

            # 容错：split划分为空则随机7:3
            if len(self.img_names) == 0:
                print(f"⚠️ 分类{('训练' if self.is_train else '验证')}集：split划分为空，改用随机7:3")
                random.seed(cfg.BASIC.SEED)
                random.shuffle(all_valid_imgs)
                split_idx = int(len(all_valid_imgs) * 0.7)
                self.img_names = all_valid_imgs[:split_idx] if self.is_train else all_valid_imgs[split_idx:]

            # 调试打印
            print(f"\n===== 分类数据集划分结果 =====")
            print(f"总有效图片数（ID关联+文件存在）：{len(all_valid_imgs)}")
            print(f"{('训练' if self.is_train else '验证')}集图片数：{len(self.img_names)}")
            label_dist = [int(self.cls_label_dict[img]) for img in self.img_names]
            print(f"{('训练' if self.is_train else '验证')}集标签分布：0类={label_dist.count(0)}, 1类={label_dist.count(1)}")
            print(f"==============================")

    # ------------------------------ 分类模式专用解析函数 ------------------------------
    def _parse_id_to_imgname(self, images_txt_path):
        """分类模式：解析images.txt → {ID: 图片名}（仅提取文件名，如images/xxx.jpg→xxx.jpg）"""
        id_to_imgname = {}
        if not os.path.exists(images_txt_path):
            print(f"⚠️ 分类模式：images.txt不存在 → {images_txt_path}")
            return id_to_imgname
        with open(images_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    print(f"警告：images.txt行格式错误 → {line}")
                    continue
                img_id = parts[0]
                img_path = parts[1]
                img_name = os.path.basename(img_path)  # 只取文件名（如N20031219G033233.jpg）
                id_to_imgname[img_id] = img_name
        return id_to_imgname

    def _parse_cls_label_by_id(self, label_txt_path):
        """分类模式：解析image_class_labels.txt → {图片名: 标签（0/1）}"""
        cls_label_dict = {}
        if not os.path.exists(label_txt_path):
            print(f"⚠️ 分类模式：image_class_labels.txt不存在 → {label_txt_path}")
            return cls_label_dict
        with open(label_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    print(f"警告：image_class_labels.txt行格式错误 → {line}")
                    continue
                img_id = parts[0]
                label = parts[1]
                # 仅当ID在images.txt中有对应图片名时，才加入字典
                if img_id in self.id_to_imgname:
                    img_name = self.id_to_imgname[img_id]
                    cls_label_dict[img_name] = label
        return cls_label_dict

    def _parse_split_by_id(self, split_txt_path):
        """分类模式：解析train_test_split.txt → {图片名: 划分标记（1/0）}"""
        split_dict = {}
        if not os.path.exists(split_txt_path):
            print(f"⚠️ 分类模式：train_test_split.txt不存在 → {split_txt_path}")
            return split_dict
        with open(split_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    print(f"警告：train_test_split.txt行格式错误 → {line}")
                    continue
                img_id = parts[0]
                split_flag = parts[1]
                # 仅当ID在images.txt中有对应图片名时，才加入字典
                if img_id in self.id_to_imgname:
                    img_name = self.id_to_imgname[img_id]
                    split_dict[img_name] = split_flag
        return split_dict

    # ------------------------------ 定位模式专用解析函数 ------------------------------
    def _parse_loc_bbox(self, box_txt_path):
        """定位模式：解析box.txt → {图片名: [x,y,w,h]}（直接按图片名匹配，不关联ID）"""
        loc_bbox_dict = {}
        if not os.path.exists(box_txt_path):
            print(f"⚠️ 定位模式：box.txt不存在 → {box_txt_path}")
            return loc_bbox_dict
        with open(box_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                # 定位集box.txt格式：直接是 图片名 x y w h（无ID）
                if len(parts) < 5:
                    print(f"警告：box.txt行格式错误 → {line}")
                    continue
                img_name = parts[0]
                bbox = [float(v) for v in parts[1:5]]
                loc_bbox_dict[img_name] = bbox
        return loc_bbox_dict

    # ------------------------------ 数据读取核心逻辑 ------------------------------
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_root, img_name)

        # 读取原始图像
        try:
            orig_img = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"读取图像失败 → {img_path} | 错误：{e}")
        orig_w, orig_h = orig_img.size

        # ========== 定位模式（loc_images）：独立逻辑 ==========
        if self.is_localize:
            # 定位集只用test_transform
            img = self.test_transform(orig_img)
            # 定位集固定标签：1类（你确认的，转0起始可减1，根据模型需求调整）
            label = self.default_loc_label - 1  # 若模型需要0起始则减1，否则直接用1
            # 获取bbox
            x, y, w, h = self.loc_bbox_dict[img_name]
            # bbox坐标转换（原始→预处理后）
            resize_size = self.crop_size
            left_x = int(max(x / orig_w * resize_size, 0))
            left_y = int(max(y / orig_h * resize_size, 0))
            right_x = int(min((x + w) / orig_w * resize_size, resize_size - 1))
            right_y = int(min((y + h) / orig_h * resize_size, resize_size - 1))
            gt_bbox = f"{left_x} {left_y} {right_x} {right_y}"
            return img, label, gt_bbox, img_name

        # ========== 分类模式（images）：ID关联逻辑 ==========
        else:
            # 分类训练用train_transform，验证用test_transform
            img = self.train_transform(orig_img) if self.is_train else self.test_transform(orig_img)
            # 分类标签（0/1，无需减1）
            label = int(self.cls_label_dict[img_name])
            return img, label

    def __len__(self):
        return len(self.img_names)