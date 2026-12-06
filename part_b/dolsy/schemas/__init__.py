from .classifier import ClassifierInput, ClassifierOutput
from .decision import DecisionInput, DecisionOutput, ReasonItem
from .extractor import ExtractorInput, ExtractorOutput
from .listing import Dimensions, ListingInput, SellerFlags
from .message import MessageInput, SellerMessage
from .rules import Category, Decision, Owner, ReasonCode

SCHEMAS = {c.__name__: c for c in [
    ListingInput, ExtractorInput, ExtractorOutput, ClassifierInput, ClassifierOutput,
    DecisionInput, DecisionOutput, MessageInput, SellerMessage]}
