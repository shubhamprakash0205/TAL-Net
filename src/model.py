import torch
import torch.nn as nn

class LocalTransformerBlock(nn.Module):
	"""Transformer encoder block whose queries attend within a local window."""

	def __init__(
		self,
		embed_dim=512,
		num_heads=4,
		mlp_ratio=0.5,
		dropout=0.1,
		temporal_length=100,
		attention_window=19,
	):
		super().__init__()

		self.temporal_length = temporal_length
		radius = attention_window // 2

		positions = torch.arange(temporal_length) #tensor([0,1,2,3,4,....,99])
		#100,1 - 1,100
		distance = (positions.unsqueeze(dim=-1) - positions.unsqueeze(dim=0)).abs()
		local_mask = distance > radius
		self.register_buffer("local_attention_mask", local_mask, persistent=False)

		self.norm1 = nn.LayerNorm(embed_dim)
		self.attention = nn.MultiheadAttention(
			embed_dim=embed_dim,
			num_heads=num_heads,
			dropout=dropout,
			batch_first=True,
		)
		self.dropout1 = nn.Dropout(dropout)

		self.norm2 = nn.LayerNorm(embed_dim)
		hidden_dim = int(embed_dim * mlp_ratio)
		self.mlp = nn.Sequential(
			nn.Linear(embed_dim, hidden_dim),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim, embed_dim),
			nn.Dropout(dropout),
		)

	def forward(self, x):
		if x.shape[1] != self.temporal_length:
			raise ValueError(
				f"Expected temporal length {self.temporal_length}, got {x.shape[1]}"
			)

		normalized = self.norm1(x)
		attended, _ = self.attention(
			normalized,
			normalized,
			normalized,
			attn_mask=self.local_attention_mask,
			need_weights=False,
		)
		x = x + self.dropout1(attended)
		x = x + self.mlp(self.norm2(x))
		return x


class LocalOffsetBiLSTM(nn.Module):
	"""Refine each boundary using three neighbouring temporal features.
	For candidate boundary j, the BiLSTM receives temporal positions
	[j-1, j, j+1]. For example, candidate j=13 receives F[12], F[13], F[14].
	Candidate indices at the video edges are clipped to valid temporal
	positions [0, T-1].
	"""

	def __init__(self, input_dim=512, hidden_dim=128, dropout=0.1):
		super().__init__()

		self.local_bilstm = nn.LSTM(
			input_size=input_dim,
			hidden_size=hidden_dim,
			num_layers=1,
			batch_first=True,
			bidirectional=True,
		)
		self.dropout = nn.Dropout(dropout)

		# Separate scalar offsets for start and end boundaries.
		self.start_offset_head = nn.Linear(hidden_dim * 2, 1)
		self.end_offset_head = nn.Linear(hidden_dim * 2, 1)

	def forward(self, temporal_features):
		# temporal_features: (B, T=100, 512)
		batch_size, temporal_length, channels = temporal_features.shape

		# There are T boundary candidates: j = 0, 1, ..., T-1.
		# For candidate j, gather temporal positions j-1, j, j+1.
		boundary_indices = torch.arange(
			temporal_length , device=temporal_features.device
		)
		relative_offsets = torch.tensor(
			[-1, 0, 1], device=temporal_features.device
		)
		temporal_indices = boundary_indices[:, None] + relative_offsets[None, :]

		# Keep every gathered temporal position inside [0, T-1].
		#temporal_indices[0] = [0, 0, 1]
		#temporal_indices[-1] = [98, 99, 99]
		temporal_indices = temporal_indices.clamp(0,temporal_length-1)
		
		####temporal_features :[b,100,512]
		#temporal_indices _example [[1,0,0],[1,2,3]]
		# windows will return (B, T, 3, 512).
		windows = temporal_features[:, temporal_indices, :]
		windows = windows.reshape(
			batch_size * (temporal_length), 3, channels
		)

		# Process every candidate's local 3-step sequence with the same BiLSTM.
		local_output, _ = self.local_bilstm(windows)  # (B*(T), 3, 2H)
		center_output = local_output[:, 1, :]         # (B*(T), 2H)
		center_output = self.dropout(center_output)

		start_offsets = torch.tanh(
			self.start_offset_head(center_output)
		).view(batch_size, temporal_length)

		end_offsets = torch.tanh(
			self.end_offset_head(center_output)
		).view(batch_size, temporal_length)

		return start_offsets, end_offsets


class TemporalBoundaryModel(nn.Module):
	"""BiLSTM + local Transformer + boundary confidence and offset heads."""

	def __init__(
		self,
		lstm_hidden_per_direction=16,
		transformer_layers=1,
		transformer_heads=4,
		attention_window=19,
		dropout=0.6,
		offset_lstm_hidden=64
	):
		super().__init__()

		self.input_dim = 400
		self.temporal_length = 100
		self.hidden_dim = 32
		self.number_of_boundaries = 100 

		# ---------------------------
		# Branch 1: BiLSTM
		# ---------------------------
        
		self.lstm_input_norm = nn.LayerNorm(self.input_dim)
		self.bilstm = nn.LSTM(
			input_size=self.input_dim,
			hidden_size=lstm_hidden_per_direction,
			num_layers=1,
			batch_first=True,
			bidirectional=True,
			dropout=dropout,
		)
		self.lstm_output_norm = nn.LayerNorm(self.hidden_dim)

		# ---------------------------
		# Branch 2: Local Transformer
		# ---------------------------
        
		self.transformer_input_projection = nn.Linear(self.input_dim, self.hidden_dim)
		self.transformer_input_norm = nn.LayerNorm(self.hidden_dim)

		self.positional_embedding = nn.Parameter(
			torch.zeros(1, self.temporal_length, self.hidden_dim)
		)
		nn.init.trunc_normal_(self.positional_embedding, std=0.02)

		self.transformer_dropout = nn.Dropout(dropout)
		self.transformer_blocks = nn.ModuleList(
			[
				LocalTransformerBlock(
				embed_dim=self.hidden_dim,
				num_heads=transformer_heads,
				dropout=dropout,
				temporal_length=self.temporal_length,
				attention_window=attention_window,
				)
			for _ in range(transformer_layers)
			]
		)
        
		self.transformer_output_norm = nn.LayerNorm(self.hidden_dim)
		
		# ---------------------------
		# Branch 3: Linear
		# ---------------------------
		self.branch3_linear = nn.Sequential(
			nn.LayerNorm(self.input_dim),
			nn.Linear(self.input_dim,self.hidden_dim * 2),
			nn.LayerNorm(self.hidden_dim * 2),
			nn.Linear(self.hidden_dim * 2, self.hidden_dim),
			nn.LayerNorm(self.hidden_dim)
		)
		self.branch3_dropout = nn.Dropout(dropout)
		
		# ---------------------------
		# Fusion
		# ---------------------------
		fused_dim = self.hidden_dim * 3  # 1024
		self.fusion_norm = nn.LayerNorm(fused_dim)
		self.fusion_dropout = nn.Dropout(dropout)

		self.temporal_fusion = nn.Sequential(
			nn.Conv1d(fused_dim, fused_dim //2 , kernel_size=3, padding=1),
			nn.GELU(),
			nn.BatchNorm1d(fused_dim // 2),
			nn.Dropout(dropout),
		)
		
				
		#100,32
		# Start and end confidence maps over boundary coordinates 0..100.
		self.boundary_classifier = nn.Conv1d(fused_dim //2, 2, kernel_size=5, padding=2)
		#nn.init.constant_(self.boundary_classifier.bias, -2.0)
		"""
		self.boundary_classifier = nn.LSTM(
			input_size = 32,
			hidden_size = 1,
			bidirectional = True,
			batch_first=True,
			num_layers = 1,
		)
		"""
		# Local BiLSTM refinement, run on 3 neighbouring temporal positions.
		self.offset_refiner_norm = nn.LayerNorm(self.input_dim)
		self.offset_refiner = LocalOffsetBiLSTM(
			input_dim=self.input_dim,
			hidden_dim=offset_lstm_hidden,
			dropout=dropout,
		)
		
    
	def forward(self, features):
		if features.ndim != 3:
			raise ValueError(
				f"Expected (B, T, C), received {tuple(features.shape)}"
			)
	
		_, temporal_length, feature_dim = features.shape
	
		if feature_dim != self.input_dim:
			raise ValueError(
			f"Expected input_dim={self.input_dim}, received {feature_dim}"
			)
		if temporal_length != self.temporal_length:
			raise ValueError(
			f"Expected temporal_length={self.temporal_length}, "
			f"received {temporal_length}"
			)
		# Branch 1: BiLSTM. 
		lstm_input = self.lstm_input_norm(features) 
		lstm_output, _ = self.bilstm(lstm_input)  # (B, 100, 512)
		lstm_output = self.lstm_output_norm(lstm_output)
		#x = torch.mean(lstm_output,dim=(1,2))
		#print(x)
		
		# Branch 2: local Transformer.
		transformer_output = self.transformer_input_projection(features)
		transformer_output = self.transformer_input_norm(transformer_output) #(B,100,512)
		transformer_output = transformer_output + self.positional_embedding #(B,100,512)
		transformer_output = self.transformer_dropout(transformer_output)
		
		for block in self.transformer_blocks:
			transformer_output = block(transformer_output)
		transformer_output = self.transformer_output_norm(transformer_output)
				
		#branch 3: Linear.
		branch3_output = self.branch3_linear(features)
		branch3_output = self.branch3_dropout(branch3_output)
		
		
		# Fuse parallel temporal representations.
		fused = torch.cat([lstm_output, transformer_output, branch3_output], dim=-1)  # (B, 100, 1024)
		fused = self.fusion_norm(fused)
		fused = self.fusion_dropout(fused)
		
		temporal_features = self.temporal_fusion(fused.transpose(1, 2)).transpose(1, 2)  # (B, 100, 512)
		#x = torch.mean(temporal_features,dim=(1,2))
		#print(x)
		# Confidence logits: (B, 100, 2).
		
		boundary_logits = self.boundary_classifier(temporal_features.permute(0,2,1)).transpose(1,2)
		#boundary_logits, _ = self.boundary_classifier(temporal_features) 
			
		# Local BiLSTM predicts fractional corrections from the three
		# neighbouring TEMPORAL feature vectors for each boundary candidate.
		# For candidate j=13, it receives temporal features [12, 13, 14].
		refiner_input = self.offset_refiner_norm(features)
		start_offsets, end_offsets = self.offset_refiner(refiner_input)
		
		
		return {
			"start_logits": boundary_logits[:, :, 0],  # (B, 100)
			"end_logits": boundary_logits[:, :, 1],    # (B, 100)
			"start_offsets": start_offsets,             # (B, 100)
			"end_offsets": end_offsets,                 # (B, 100)
			}
	

if __name__ == "__main__":
    model = TemporalBoundaryModel()
    dummy_input = torch.randn(2, 100, 400)

    predictions = model(dummy_input)

    print("Input:", tuple(dummy_input.shape))
    for name, value in predictions.items():
        print(f"{name}: {tuple(value.shape)}")

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(f"Trainable parameters: {total_parameters:,}")







