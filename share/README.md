# 描いた羊をシェアのサムネにする

Firebase Hostingは決まったファイルしか返せないので、人ごとに違うサムネはCloudflare Workers（無料枠）で作っています。
シェアの確認画面で「保存してシェアする」を押すと、絵（線のデータだけ）をWorkers KVに保存し、短いリンクを作ります。1年で自動的に消えます。
無料枠で保存できるのは1日1000枚までで、超えた分は絵をリンクに詰め込む方式に自動で切り替わります。

```
cd share
npx wrangler login     # 初回だけ
npx wrangler deploy
```

表示された `https://hitsuji.〇〇.workers.dev` を `2027/sheep.js` の `SHARE` に書くと、サムネが描いた絵になります。空のままだと、サムネは全員共通のカードになります。

`templates.bin` は判定ごとの下地（はんこ・題字・結果の文字）です。

保存した絵を消すとき（番号はリンクの `/n/` のあとの文字）:

```
npx wrangler kv key delete --binding DRAWINGS --remote -- "番号"
```
