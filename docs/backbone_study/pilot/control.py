"""Repeat the identical pilot for a second ResNet50 checkpoint in a separate folder."""
from . import probe


if __name__=='__main__':
    probe.NAMES = ('resnet50',)
    probe.FILES = (probe.HERE/'weights/resnet50-11ad3fa6.pth',)
    probe.HERE = probe.HERE/'v2'
    probe.run()
