from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
import logging

logger = logging.getLogger(__name__)

class HuggingFaceEncoder(nn.Module):
    """
    Wrapper for HuggingFace Transformers vision models (e.g., DINOv2, ViT, Swin).
    Extracts embeddings (e.g. pooler_output or last_hidden_state) for downstream tasks.
    """
    
    def __init__(
        self,
        model_name_or_path: str = "facebook/dinov2-base",
        pretrained: bool = True,
        in_channels: int = 3, # Most HF ViTs expect 3 channels
        output_hidden_states: bool = False,
        **kwargs
    ):
        """
        Args:
            model_name_or_path: HuggingFace model hub name or local path.
            pretrained: Whether to load pre-trained weights.
            in_channels: Number of input channels (Note: Some models may require custom patching for 1 channel).
            output_hidden_states: If True, returns all hidden states instead of just the pooled output.
        """
        super().__init__()
        self.model_name = model_name_or_path
        self.output_hidden_states = output_hidden_states
        
        logger.info(f"Initializing HuggingFace Encoder: {model_name_or_path}, Pretrained: {pretrained}")
        
        try:
            config = AutoConfig.from_pretrained(
                model_name_or_path, 
                output_hidden_states=output_hidden_states,
                **kwargs
            )
            
            if pretrained:
                self.encoder = AutoModel.from_pretrained(model_name_or_path, config=config, add_pooling_layer=False)
            else:
                self.encoder = AutoModel.from_config(config)

            # NOTE: HuggingFace ViTs heavily hardcode 3 channels. 
            # If in_channels == 1, we must dynamically patch the patch_embeddings convolution.
            if in_channels != 3:
                self._patch_input_channels(in_channels)
                
        except Exception as e:
            logger.error(f"Failed to create HuggingFace model '{model_name_or_path}': {str(e)}")
            raise

    def _patch_input_channels(self, in_channels: int):
        """
        Attempts to patch the first convolution layer to accept `in_channels`.
        This is a common requirement when using RGB pre-trained models on Grayscale medical images.
        """
        logger.info(f"Patching HF Model {self.model_name} to accept {in_channels} channels.")
        
        patched = False
        # Search for common embedding names in ViTs/Swin
        for name, module in self.encoder.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                # E.g., embeddings.patch_embeddings.projection
                new_conv = nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=module.out_channels,
                    kernel_size=module.kernel_size,
                    stride=module.stride,
                    padding=module.padding,
                    bias=module.bias is not None
                )
                
                # We can initialize the new weights by averaging the original 3 channels
                # This often works better than random initialization for grayscale
                with torch.no_grad():
                    new_conv.weight.copy_(module.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
                    if module.bias is not None:
                        new_conv.bias.copy_(module.bias)
                        
                # Replace module
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                if parent_name == "":
                    setattr(self.encoder, child_name, new_conv)
                else:
                    parent_module = self.encoder.get_submodule(parent_name)
                    setattr(parent_module, child_name, new_conv)
                patched = True
                break
                
        if not patched:
            logger.warning("Could not automatically patch input channels. Model might crash if given 1-channel data.")

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        """
        Forward pass.
        Returns the embedding vector (CLS token or pooled state).
        """
        outputs = self.encoder(pixel_values=x)
        
        if self.output_hidden_states:
            return outputs.hidden_states
            
        # Try to return the pooled output or the CLS token
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            # DINOv2 / ViT typically returns shape (B, N, D). CLS token is usually index 0.
            return outputs.last_hidden_state[:, 0, :]
        else:
            # Fallback
            return outputs[0]

    def get_embedding_dim(self) -> int:
        """
        Get the dimension of the final embedding.
        """
        if hasattr(self.encoder.config, "hidden_size"):
            return self.encoder.config.hidden_size
        raise AttributeError(f"Cannot determine embedding dimension for {self.model_name}")
