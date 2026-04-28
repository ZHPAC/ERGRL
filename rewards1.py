import re
import torch
import torch.nn.functional as F
from models import SeperateT5EncoderClassifier

EMOTION_GENERIC_PATTERNS = (
    "i'm sorry you feel",
    "i am sorry you feel",
    "that sounds so",
    "you must be",
    "i understand how you feel",
    "that must be",
)


class Rewards():
    """
    compute the rewards, please note that the parameters in this class are fixed.
    """

    def __init__(self, model_args=None):
        super(Rewards, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("use original classifier model")
        self.emo_classifier_model = SeperateT5EncoderClassifier("base", 3)  # emo
        self.emo_classifier_model.load_state_dict(
            torch.load("saved/empathy/1667030885/model.pt", map_location=self.device))

        self.exp_classifier_model = SeperateT5EncoderClassifier("base", 3)  # exp
        self.exp_classifier_model.load_state_dict(
            torch.load("saved/empathy/1667009478/model.pt", map_location=self.device))

        self.int_classifier_model = SeperateT5EncoderClassifier("base", 3)  # int
        self.int_classifier_model.load_state_dict(
            torch.load("saved/empathy/1667016350/model.pt", map_location=self.device))

        self.emo_classifier_model.to(self.device)
        self.exp_classifier_model.to(self.device)
        self.int_classifier_model.to(self.device)

        self.empathy_loss_function = torch.nn.CrossEntropyLoss().to(self.device)

        self.lambda_empathy = 0.6 if model_args is None else model_args.lambda_empathy
        self.lambda_emotion = 0.4 if model_args is None else model_args.lambda_emotion
        self.use_confidence_reward = False if model_args is None else model_args.use_confidence_reward
        self.confidence_margin_weight = 0.5 if model_args is None else model_args.confidence_margin_weight
        self.confidence_entropy_weight = 0.1 if model_args is None else model_args.confidence_entropy_weight

        self.use_quality_reward = False if model_args is None else model_args.use_quality_reward
        self.quality_relevance_weight = 0.3 if model_args is None else model_args.quality_relevance_weight
        self.quality_diversity_weight = 0.05 if model_args is None else model_args.quality_diversity_weight
        self.quality_length_weight = 0.05 if model_args is None else model_args.quality_length_weight
        self.quality_min_length = 8 if model_args is None else model_args.quality_min_length

        self.emotion_reward_alpha = 0.7 if model_args is None else model_args.emotion_reward_alpha
        self.emotion_reward_beta = 0.3 if model_args is None else model_args.emotion_reward_beta
        self.emotion_use_margin_match = True if model_args is None else model_args.emotion_use_margin_match

        self.emotion_min_tokens = 4 if model_args is None else model_args.emotion_min_tokens
        self.emotion_short_penalty = 0.2 if model_args is None else model_args.emotion_short_penalty
        self.emotion_repeat_penalty = 0.3 if model_args is None else model_args.emotion_repeat_penalty
        self.emotion_generic_penalty = 0.2 if model_args is None else model_args.emotion_generic_penalty
        self.emotion_reward_clip = 5.0 if model_args is None else model_args.emotion_reward_clip

        self.use_emotion_reward = self.lambda_emotion > 0
        self.emotion_classifier_model = None
        self.emotion_no_response_token = "[NO_RESPONSE]" if model_args is None else model_args.emotion_no_response_token
        if self.use_emotion_reward:
            classifier_size = "base" if model_args is None else model_args.emotion_classifier_size
            classifier_path = "saved/emotion/model.pt" if model_args is None else model_args.emotion_classifier_path
            num_labels = 32 if model_args is None else model_args.emotion_num_labels
            print(f"use emotion classifier model: {classifier_path}")
            self.emotion_classifier_model = SeperateT5EncoderClassifier(classifier_size, num_labels)
            self.emotion_classifier_model.load_state_dict(torch.load(classifier_path, map_location=self.device))
            self.emotion_classifier_model.to(self.device)
        self.last_reward_stats = {}

    def predict_empathy(self, context, generated_response):
        """
        return predicted empahty labels from three aspects.
        """
        self.emo_classifier_model.eval()
        self.exp_classifier_model.eval()
        self.int_classifier_model.eval()

        with torch.no_grad():
            logit_emo = self.emo_classifier_model(context, generated_response)
            logit_exp = self.exp_classifier_model(context, generated_response)
            logit_int = self.int_classifier_model(context, generated_response)

        return logit_emo, logit_exp, logit_int

    def calc_empathy_score(self, context, generated_response, emo_label, exp_label, int_label):  # one context
        """
        this for test, we we design the appropriate rewarad for empathy.
        """
        emo_pred, exp_pred, int_pred = self.predict_empathy(context, generated_response)

        softmax = torch.nn.Softmax(dim=1)

        emo_probs = softmax(emo_pred)
        emo_log_probs = torch.log(emo_probs)
        emo_label = emo_label.view(-1, 1).long().to(emo_pred.device)
        emo_loss_per_sample = -emo_log_probs.gather(1, emo_label)
        emo_loss_per_sample = emo_loss_per_sample

        exp_probs = softmax(exp_pred)
        exp_log_probs = torch.log(exp_probs)
        exp_label = exp_label.view(-1, 1).long().to(exp_pred.device)
        exp_loss_per_sample = -exp_log_probs.gather(1, exp_label)
        exp_loss_per_sample = exp_loss_per_sample

        int_probs = softmax(int_pred)
        int_log_probs = torch.log(int_probs)
        int_label = int_label.view(-1, 1).long().to(int_pred.device)
        int_loss_per_sample = -int_log_probs.gather(1, int_label)
        int_loss_per_sample = int_loss_per_sample

        emo_loss = emo_loss_per_sample
        exp_loss = exp_loss_per_sample
        int_loss = int_loss_per_sample

        empathy_loss = emo_loss + exp_loss + int_loss
        score = torch.exp(-empathy_loss)
        return score

    def _target_probs(self, logits, labels):
        probs = F.softmax(logits, dim=1)
        labels = labels.view(-1, 1).long().to(logits.device)
        target_probs = probs.gather(1, labels)

        mask = torch.ones_like(probs, dtype=torch.bool)
        mask.scatter_(1, labels, False)
        best_negative_probs = probs.masked_fill(~mask, -1.0).max(dim=1, keepdim=True).values
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1, keepdim=True)
        return target_probs, best_negative_probs, entropy

    def _masked_mean_pool(self, hidden_states, attention_mask):
        masked = hidden_states * attention_mask.unsqueeze(-1)
        return masked.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp_min(1.0)

    def _semantic_relevance_score(self, context, generated_response):
        encoder = self.emo_classifier_model
        batch_context, batch_response = encoder._preprocess(context, generated_response)
        batch_context = {k: v.to(self.device) for k, v in batch_context.items()}
        batch_response = {k: v.to(self.device) for k, v in batch_response.items()}

        with torch.no_grad():
            context_hidden = encoder.context_encoder(**batch_context)["last_hidden_state"]
            response_hidden = encoder.response_encoder(**batch_response)["last_hidden_state"]

        context_repr = self._masked_mean_pool(context_hidden, batch_context["attention_mask"].float())
        response_repr = self._masked_mean_pool(response_hidden, batch_response["attention_mask"].float())
        cosine_sim = F.cosine_similarity(context_repr, response_repr, dim=1)
        return ((cosine_sim + 1.0) / 2.0).view(-1, 1)

    def _tokenize_text(self, text):
        return re.findall(r"\w+", text.lower())

    def _surface_quality_score(self, generated_response):
        quality_scores = []
        for response_text in generated_response:
            response_tokens = self._tokenize_text(response_text)
            if not response_tokens:
                quality_scores.append(0.0)
                continue

            response_set = set(response_tokens)
            diversity = len(response_set) / max(len(response_tokens), 1)
            length_ratio = min(len(response_tokens), self.quality_min_length) / max(self.quality_min_length, 1)
            quality_scores.append(
                self.quality_diversity_weight * diversity
                + self.quality_length_weight * length_ratio
            )

        return torch.tensor(quality_scores, dtype=torch.float32, device=self.device).view(-1, 1)

    def calc_confidence_bonus(self, context, generated_response, emo_label, exp_label, int_label):
        emo_pred, exp_pred, int_pred = self.predict_empathy(context, generated_response)
        emo_target, emo_negative, emo_entropy = self._target_probs(emo_pred, emo_label)
        exp_target, exp_negative, exp_entropy = self._target_probs(exp_pred, exp_label)
        int_target, int_negative, int_entropy = self._target_probs(int_pred, int_label)

        margin_score = (
                               (emo_target - emo_negative)
                               + (exp_target - exp_negative)
                               + (int_target - int_negative)
                       ) / 3.0
        entropy_penalty = (emo_entropy + exp_entropy + int_entropy) / 3.0
        confidence_bonus = (
                self.confidence_margin_weight * margin_score
                - self.confidence_entropy_weight * entropy_penalty
        )
        return confidence_bonus.view(-1)

    def calc_quality_score(self, context, generated_response):
        semantic_score = self._semantic_relevance_score(context, generated_response)
        surface_score = self._surface_quality_score(generated_response)
        return (self.quality_relevance_weight * semantic_score + surface_score).view(-1)

    def _safe_log(self, x, eps=1e-8):
        return torch.log(torch.clamp(x, min=eps))

    def _repeat_ratio(self, response):
        tokens = response.lower().strip().split()
        if len(tokens) <= 1:
            return 0.0
        unique_count = len(set(tokens))
        return max(0.0, 1.0 - unique_count / float(len(tokens)))

    def _generic_indicator(self, response):
        text = response.lower().strip()
        return float(any(p in text for p in EMOTION_GENERIC_PATTERNS))

    def _compute_emotion_gate(self, context, generated_response):
        """
        根据情绪分类的不确定性计算 gating 权重 g ∈ [0,1]
        """
        self.emotion_classifier_model.eval()

        with torch.no_grad():
            logits = self.emotion_classifier_model(context, generated_response)
            probs = F.softmax(logits, dim=1)

        # 计算 entropy
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)  # [batch]

        # ⭐ 归一化（非常关键）
        max_entropy = torch.log(torch.tensor(probs.size(1), device=entropy.device))
        entropy_norm = entropy / max_entropy  # ∈ [0,1]

        # ⭐ gating（温度=5）
        g = torch.sigmoid(-entropy_norm * 5.0)

        return g  # [batch]

    def calc_emotion_score(self, context, generated_response, emotion_label):
        self.emotion_classifier_model.eval()

        with torch.no_grad():
            logits_xy = self.emotion_classifier_model(context, generated_response)
            probs_xy = F.softmax(logits_xy, dim=1)

            # context-only baseline probability p(e*|x)
            no_response_inputs = [self.emotion_no_response_token] * len(generated_response)
            logits_x = self.emotion_classifier_model(context, no_response_inputs)
            probs_x = F.softmax(logits_x, dim=1)

        labels = emotion_label.view(-1).long().to(probs_xy.device)
        target_probs_xy = probs_xy.gather(1, labels.view(-1, 1)).squeeze(1)
        target_probs_x = probs_x.gather(1, labels.view(-1, 1)).squeeze(1)

        if self.emotion_use_margin_match:
            other_probs = probs_xy.clone()
            other_probs.scatter_(1, labels.view(-1, 1), float("-inf"))
            max_other = torch.max(other_probs, dim=1).values
            r_match = target_probs_xy - max_other
        else:
            r_match = self._safe_log(target_probs_xy)

        r_gain = self._safe_log(target_probs_xy) - self._safe_log(target_probs_x)

        token_lens = torch.tensor(
            [len(r.strip().split()) for r in generated_response],
            dtype=torch.float32,
            device=probs_xy.device,
        )
        len_penalty = (token_lens < float(self.emotion_min_tokens)).float() * self.emotion_short_penalty

        repeat_penalty = torch.tensor(
            [self.emotion_repeat_penalty * self._repeat_ratio(r) for r in generated_response],
            dtype=torch.float32,
            device=probs_xy.device,
        )

        generic_penalty = torch.tensor(
            [self.emotion_generic_penalty * self._generic_indicator(r) for r in generated_response],
            dtype=torch.float32,
            device=probs_xy.device,
        )

        emotion_score = (
                self.emotion_reward_alpha * r_match
                + self.emotion_reward_beta * r_gain
                - len_penalty
                - repeat_penalty
                - generic_penalty
        )
        emotion_score = torch.clamp(emotion_score, -self.emotion_reward_clip, self.emotion_reward_clip)
        return emotion_score

    def forward(self, context, generated_response,
                emo_label, exp_label, int_label, emotion_label=None):
        emp_score = self.calc_empathy_score(context, generated_response,
                                            emo_label, exp_label, int_label).view(-1)
        confidence_score = torch.zeros_like(emp_score)
        if self.use_confidence_reward:
            confidence_score = self.calc_confidence_bonus(
                context, generated_response, emo_label, exp_label, int_label
            )

        quality_score = torch.zeros_like(emp_score)
        if self.use_quality_reward:
            quality_score = self.calc_quality_score(context, generated_response)

        emp_total = emp_score + confidence_score + quality_score

        if not self.use_emotion_reward:
            self.last_reward_stats = {
                "base_reward": emp_score.mean().item(),
                "confidence_reward": confidence_score.mean().item(),
                "quality_reward": quality_score.mean().item(),
                "emotion_reward": 0.0,
                "total_reward": emp_total.mean().item(),
            }
            return emp_total

        if emotion_label is None:
            raise ValueError("Emotion labels are required when lambda_emotion > 0.")

        # emotion_score = self.calc_emotion_score(context, generated_response, emotion_label)
        # total_reward = self.lambda_empathy * emp_total + self.lambda_emotion * emotion_score
        emotion_score = self.calc_emotion_score(context, generated_response, emotion_label)

        # ===== Gating 融合 =====
        g = self._compute_emotion_gate(context, generated_response)  # [batch]

        # ⭐ 很重要：缩放 emotion（否则还是会炸）
        emotion_score_scaled = emotion_score * 0.2

        total_reward = (1 - g) * emp_total + g * emotion_score_scaled
        self.last_reward_stats = {
            "base_reward": emp_score.mean().item(),
            "confidence_reward": confidence_score.mean().item(),
            "quality_reward": quality_score.mean().item(),
            "emotion_reward": emotion_score.mean().item(),
            "gate_mean": g.mean().item(),
            "total_reward": total_reward.mean().item(),
        }
        return total_reward

