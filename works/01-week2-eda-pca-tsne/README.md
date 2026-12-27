# 第二週：資料視覺化、探索分析與降維

課程：機器學習｜課堂筆記本：00_warmup、00_EDA、01_PCA、02_tSNE（在 Colab 執行）

## 1. 暖身：兩檔股票放在同一個起點比較
把 Tesla 和 Nvidia 的股價都換算成「第一天 = 100」，兩條線才能直接比較漲跌幅度。

![股價比較](images/stock.png)

## 2. 探索分析：企鵝的四項身體測量值
Gentoo（綠）在嘴深、鰭長、體重上都和另外兩種分得很開；Adelie 和 Chinstrap 主要靠嘴長區分。

![散布圖矩陣](images/pairplot.png)

## 3. PCA：把 4 個測量值壓成 2 維
PC1 保留 69% 的資訊、PC2 保留 19%，兩個合計約 88%。壓成平面後 Gentoo 仍然獨立一群，Adelie 和 Chinstrap 有一部分重疊。

![PCA](images/pca.png)

## 4. t-SNE：圖要小心解讀
乳癌資料（良性／惡性）用 t-SNE 畫圖：
- 換 perplexity（5、30、50），群的形狀和大小就不一樣。
- 換亂數種子，整張圖會旋轉或翻轉。

所以 t-SNE 適合看「有沒有分群」，但群的大小、群和群之間的距離不能直接解讀。

![perplexity 比較](images/tsne_perplexity.png)
![種子比較](images/tsne_seed.png)
