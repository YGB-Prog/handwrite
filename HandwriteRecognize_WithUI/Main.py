import wx
from src.UI import MainWindow

if __name__ == "__main__":
    app = wx.App()
    win = MainWindow(title='手写行为识别', size=(1000, 620))
    win.Show()
    app.MainLoop()
