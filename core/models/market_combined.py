"""Small market branch, market loss cut at the path head: market state is shaped by stock tasks only."""
import torch
from torch import nn
from core.models.market_routes import MarketRoute, _stop
from core.models.temporal_joint import MaskedTemporal, OrderedReadout


class MarketCombined(MarketRoute):
    def __init__(self):
        super().__init__('stock_only')
        self.market = MaskedTemporal(17, 8)
        self.market_read = OrderedReadout(8, 8)
        self.market_path = nn.Linear(8, 10)
        self.context_market = nn.Linear(8, 16, bias=False)
        self.market_path.register_forward_pre_hook(_stop)
