// Benchmark common-prefix retrieval with exact per-column checks against full CSC.
#include<bits/stdc++.h>
using namespace std;
using Clock=chrono::steady_clock;
double ms(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
struct Entry{uint16_t row,value;};
struct Triple{int row,gene,value;};
struct Index{vector<int> ptr,stop;vector<Entry> data;double build;};
static_assert(sizeof(Entry)==4&&sizeof(int)==4);
vector<int> parse(string s){istringstream is(s);return vector<int>(istream_iterator<int>(is),{});}
int main(int argc,char**argv){
 assert(argc==4);ifstream in(argv[1],ios::binary),plan(argv[2]),trace(argv[3]);assert(in&&plan&&trace);
 auto read=[&](int n){vector<int>x(n);in.read((char*)x.data(),4*n);assert(in);return x;};
 auto h=read(3);int R=h[0],G=h[1],N=h[2];auto row=read(R+1),id=read(N),v=read(N);
 assert(R<65536&&*max_element(v.begin(),v.end())<65536&&*min_element(v.begin(),v.end())>=0);
 auto build=[&](vector<int> stop){
  auto t=Clock::now();Index x;x.stop=move(stop);x.ptr.resize(G+1);
  for(int i=0;i<R;i++)for(int j=row[i];j<row[i+1];j++)if(i<x.stop[id[j]])x.ptr[id[j]+1]++;
  partial_sum(x.ptr.begin(),x.ptr.end(),x.ptr.begin());x.data.resize(x.ptr.back());auto cur=x.ptr;
  for(int i=0;i<R;i++)for(int j=row[i];j<row[i+1];j++)if(i<x.stop[id[j]])
      x.data[cur[id[j]]++]={(uint16_t)i,(uint16_t)v[j]};
  x.build=ms(t);return x;
 };
 vector<Index> ix;string line;
 for(int j=0;j<4;j++){
   getline(plan,line);auto st=parse(line);assert((int)st.size()==G);
   ix.push_back(build(st));assert((int)ix.back().data.size()<=N/20);
 }
 ix.push_back(build(vector<int>(G,R)));
 vector<vector<int>> Q;while(getline(plan,line))Q.push_back(parse(line));
 auto &all=ix.back();vector<char> seen(G);
 vector<Triple> out;vector<int> q;mt19937 gen(872);int seq=-1;
 vector<string> names={"whole","flat","depth","three","full","scan"};
 cout<<"seq,trial,method,ms,rows_skipped,nnz_skipped,gather,returned,bytes,build_ms\n";
 while(getline(trace,line)){
  auto batch=parse(line);
  for(int trial=0;trial<(seq<0?1:3);trial++){
   vector<int> ord={0,1,2,3,4,5};shuffle(ord.begin(),ord.end(),gen);
   for(int m:ord){
    auto t=Clock::now();out.clear();q.clear();int stop=m==5?0:R;
    for(int i:batch)for(int g:Q[i])if(!seen[g]){
      seen[g]=1;q.push_back(g);if(m!=5)stop=min(stop,ix[m].stop[g]);
    }
    if(stop>0){
      auto &x=ix[m];
      for(int g:q)for(int j=x.ptr[g];j<x.ptr[g+1]&&x.data[j].row<stop;j++)
        out.push_back({x.data[j].row,g,x.data[j].value});
    }
    int got=out.size();
    for(int i=stop;i<R;i++)for(int j=row[i];j<row[i+1];j++)if(seen[id[j]])out.push_back({i,id[j],v[j]});
    for(int g:q)seen[g]=0;
    double time=ms(t);
    auto cur=all.ptr;
    for(auto z:out){
        int j=cur[z.gene]++;assert(j<all.ptr[z.gene+1]);auto e=all.data[j];
        assert(z.row==e.row&&z.value==e.value);
    }
    int length=0;for(int g:q){assert(cur[g]==all.ptr[g+1]);length+=all.ptr[g+1]-all.ptr[g];}
    assert(length==(int)out.size());
    if(seq>=0)cout<<seq<<','<<trial<<','<<names[m]<<','<<time<<','<<stop<<','<<row[stop]<<','<<got<<','<<out.size()<<','<<(m==5?0:4*(2*G+1+ix[m].data.size()))<<','<<(m==5?0:ix[m].build)<<'\n';
   }
  }
  seq++;
 }
}
