#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <ctime>
#include <bitset>
#include <cstdint>
#include <queue>
#include <fstream>  
#include <sstream>  
#include <string> 
#include <omp.h>
#include <chrono>
#include <ctime>
#include <iomanip>
//#include <intrin.h>
#include <bit>
#include <immintrin.h>
#include <array>
#include <atomic>
using namespace std;
const int n = 4;
const int l = 1;
std::atomic<long long> cntxpypeq{ 0 };
long long cntpre = 0;
std::atomic<long long> cntXP{ 0 };
std::atomic<long long> cntXP1{ 0 };
std::atomic<long long> cntXPYP{ 0 };
std::atomic<long long> cnt2{ 0 };
std::atomic<long long> cnt1{ 0 };
std::atomic<long long> cnt{ 0 };
std::atomic<long long> cnteq{ 0 };
std::atomic<long long> cntgood{ 0 };
std::atomic<int> rank_r[2 * n];


const uint64_t my0 = pow(2, (n / 2)) - 1;
const uint64_t my1 = pow(2, (n / 2 - 1)) - 1;
const uint64_t my2 = pow(2, (n / 2 - 2)) - 1;

const uint64_t mq = pow(2, n - 1) - 2;
const uint64_t m = pow(2, n) - 1;
//const uint64_t mr = pow(2, 2 * n) - 1;
//const uint64_t m2 = pow(2, 2 * n - 4) - 1;
const uint64_t m3 = pow(2, n - 2) - 1;
const uint64_t m1 = 1;

// PreXP for multi thread
struct XPRecord {
    std::uint32_t XP;
    int revpos;
    bool revx;
};

std::vector<XPRecord> A;

//Good results
struct GoodResult {
    uint32_t XP;
    uint32_t XQ;
    uint32_t YP;
    uint32_t YQ;
    uint32_t qm;
};
std::vector<GoodResult> good_results;

/*
uint32_t reverseBits(uint32_t n) {
    n = (n >> 1 & 0x55555555) | (n << 1 & 0xAAAAAAAA);
    n = (n >> 2 & 0x33333333) | (n << 2 & 0xCCCCCCCC);
    n = (n >> 4 & 0x0F0F0F0F) | (n << 4 & 0xF0F0F0F0);
    n = (n >> 8 & 0x00FF00FF) | (n << 8 & 0xFF00FF00);
    return (n >> 16) | (n << 16);
}
*/
uint32_t reverseBits(uint32_t num) {
    // 先翻转32位
    num = ((num & 0x55555555) << 1) | ((num & 0xAAAAAAAA) >> 1);
    num = ((num & 0x33333333) << 2) | ((num & 0xCCCCCCCC) >> 2);
    num = ((num & 0x0F0F0F0F) << 4) | ((num & 0xF0F0F0F0) >> 4);
    num = ((num & 0x00FF00FF) << 8) | ((num & 0xFF00FF00) >> 8);
    // num = ((num & 0x0000FFFF) << 16) | ((num & 0xFFFF0000) >> 16);
    num >>= (16 - n / 2);
    return num;
}


/*
uint32_t reverseBits(uint32_t num) {
    uint32_t reversed = 0;
    for (int i = 0; i < n / 2; i++) {
        // 将reversed左移一位，为下一位腾出空间
        reversed <<= 1;
        // 取num的最低位，添加到reversed中
        reversed |= (num & 1);
        // num右移一位，处理下一位
        num >>= 1;
    }
    return reversed;
}
*/
/*
int countOnes(uint32_t n) {
    uint32_t count = 0;
    while (n != 0) {
        n = n & (n - 1);
        count++;
    }
    return count;
}
*/
int countOnes(uint32_t n) {
    n = (n & 0x55555555) + ((n >> 1) & 0x55555555); // 每两位统计
    n = (n & 0x33333333) + ((n >> 2) & 0x33333333); // 每四位统计
    n = (n & 0x0F0F0F0F) + ((n >> 4) & 0x0F0F0F0F); // 每八位统计
    n = (n & 0x00FF00FF) + ((n >> 8) & 0x00FF00FF); // 每十六位统计
    n = (n & 0x0000FFFF) + ((n >> 16) & 0x0000FFFF); // 最终统计
    return n;
}


void search(uint32_t& XP, uint32_t& YP, uint32_t& XQ, uint32_t& YQ, uint32_t& qm, uint32_t(&P)[n][2], uint32_t(&nP)[n][2], int(&PSr)[n], int(&PSi)[n], int t, int& ipos) {
    uint32_t qcx, qcy;
    //uint32_t m1 = m >> (n - t);
    uint32_t XQt, YQt;
    int num;

    for (uint32_t mt = 0; mt < 8; mt++) {//set qxt,qyt,qxn+1-t,qyn+1-t  mt:xqt,xqn+1-t,yqn+1-t
        //if ((t == ipos) && (((mt & 2) >> 1) == 1)) continue;
        //XQ = XQ | (((m3 >> 2) & 1) << (n - 3));

        if ((t == ipos) && (((mt >> 2) & 1) == 1)) continue;
        if ((t == (n + 1 - ipos)) && (((mt >> 1) & 1) == 1)) continue;
        //XQt = XQ | ((mt & 4) << (n - t-2));//set xqt
        //XQt = XQt | ((mt & 2) << (t - 2));//set xqn+1-t
        //YQt = YQ | ((mt & 1) << (t - 1));//set yqn+1-t
        //YQt = YQt | ((((qm >> (t - 1)) & 1) ^ ((mt & 4) >> 2) ^ ((mt & 2) >> 1) ^ (mt & 1)) << (n - t));//set Qyt
        XQt = XQ | ((mt & 4) << (n - t - 2)) | ((mt & 2) << (t - 2));
        YQt = YQ | ((mt & 1) << (t - 1)) | ((((qm >> (t - 1)) & 1) ^ ((mt & 4) >> 2) ^ ((mt & 2) >> 1) ^ (mt & 1)) << (n - t));
        // qcx = (XQt >> (n - t)) ^ (XQt & m1);
        // qcy = (YQt >> (n - t)) ^ (YQt & m1);
        // if (((countOnes(qcx & (~P[t][0])) + countOnes(qcy & (~P[t][1]))) == PSr[t]) && ((countOnes((qcx ^ (XP & m1)) & P[t][0]) + countOnes((qcy ^ (YP & m1)) & P[t][1])) == PSi[t])) {
        qcx = (XQt >> (n - t)) ^ XQt;
        qcy = (YQt >> (n - t)) ^ YQt;
        //__popcnt64(((uint64_t)P[k][0] << 32) | P[k][1]);
        //__popcnt64(((qcx & nP[t][0]) << 32) | (qcy & nP[t][1]))
        //__popcnt64(((qcx ^ XP) & P[t][0]) | ((qcy ^ YP) & P[t][1]))
        if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1]))) == PSr[t]) &&
            (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1]))) == PSi[t])) {
        //if ((__popcnt64(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1])) == PSr[t]) && (__popcnt64(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1])) == PSi[t])) {
            if (t < n / 2) {
                search(XP, YP, XQt, YQt, qm, P, nP, PSr, PSi, t + 1, ipos);
            }
            else {

                bool flag = true;
                for (int j = n / 2 + 1; j < n; j++) {
                    //m2 = m >> (n - j);
                    //qcx = (XQt >> (n - j)) ^ (XQt & m2);
                    //qcy = (YQt >> (n - j)) ^ (YQt & m2);
                    qcx = (XQt >> (n - j)) ^ XQt;
                    qcy = (YQt >> (n - j)) ^ YQt;
                    //if (((countOnes(qcx & (~P[j][0])) + countOnes(qcy & (~P[j][1]))) != PSr[j]) || ((countOnes((qcx ^ (XP & m2)) & P[j][0]) + countOnes((qcy ^ (YP & m2)) & P[j][1])) != PSi[j])) {
                    //if (((__popcnt(qcx & nP[j][0]) + __popcnt(qcy & nP[j][1])) != PSr[j]) || ((__popcnt((qcx ^ XP) & P[j][0]) + __popcnt((qcy ^ YP) & P[j][1])) != PSi[j])) {
                    //if ((__popcnt64(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1])) != PSr[j]) || (__popcnt64(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1])) != PSi[j])) {
                    if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1]))) != PSr[j]) ||
                            (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1]))) != PSi[j])) {
                        flag = false;
                        break;
                    }
                }
                if (flag) {
                    cntgood.fetch_add(1, std::memory_order_relaxed);
                    if (XP == YP) cntxpypeq.fetch_add(1, std::memory_order_relaxed);
                    #pragma omp critical(good_results_push)
                    {
                        good_results.push_back({ XP, XQt, YP, YQt,qm });
                    }
                    /*
                    std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
                    std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    std::cout << "xq: " << std::bitset<n>(XQt) << std::endl;
                    std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                    std::cout << "yq: " << std::bitset<n>(YQt) << std::endl;
                    std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                    */
                }
            }
        }

    }
}

void searchrev(uint32_t& XP, uint32_t& YP, uint32_t& XQ, uint32_t& YQ, uint32_t& qm, uint32_t(&P)[n][2], uint32_t(&nP)[n][2], int(&PSr)[n], int(&PSi)[n], int t, int& ipos, bool revx, bool revy, bool revxy, bool swapxy, bool swaprevxy, bool naltrevy, bool naltconjrev) {
    uint32_t qcx, qcy;
    //uint32_t m1 = m >> (n - t);
    uint32_t XQt, YQt, yt;
    bool revx1, revy1, swapxy1, swaprevxy1, naltrevy1, revxy1, naltconjrev1;
    int num;
    //if (t == ipos) { num = 4; }
    //else { num = 8; }
    //if ((t == 2) && (XP == YP)) { num = 4; }
    for (uint32_t mt = 0; mt < 8; mt++) {//set qxt,qyt,qxn+1-t,qyn+1-t  mt:xqt,xqn+1-t,yqn+1-t
        revx1 = revx; revy1 = revy; swapxy1 = swapxy; swaprevxy1 = swaprevxy; naltrevy1 = naltrevy; revxy1 = revxy; naltconjrev1 = naltconjrev;
        yt = ((qm >> (t - 1)) & 1) ^ ((mt & 4) >> 2) ^ ((mt & 2) >> 1) ^ (mt & 1);//yqt

        if ((t == ipos) && (((mt >> 2) & 1) == 1)) continue;


        if (revxy) {
            if ((mt == 2) || (mt == 3)) { revxy1 = false; }     //xqt=0;xqn+1-t=1; 1 -1
            if ((mt == 4) || (mt == 5)) { continue; }          //xqt=1;xqn+1-t=0; -1 1
        }
        if (revx) {
            if (((XP >> (t - 1)) & 1) == 0)
            {
                if ((mt == 2) || (mt == 3)) { revx1 = false; }     //xqt=0;xqn+1-t=1; 1 -1
                if ((mt == 4) || (mt == 5)) { continue; }          //xqt=1;xqn+1-t=0; -1 1
            }
            else
            {
                if ((mt == 0) || (mt == 1)) { revx1 = false; }     //xqt=0;xqn+1-t=0; i i
                if ((mt == 6) || (mt == 7)) { continue; }          //xqt=1;xqn+1-t=1; -i -i
            }
        }
        if (revy) {
            if (((YP >> (t - 1)) & 1) == 0)
            {
                if ((yt == 0) && ((mt & 1) == 0)) { revy1 = false; }     //yqt=0;yqn+1-t=0; 1 1
                if ((yt == 1) && ((mt & 1) == 1)) { continue; }          //yqt=1;yqn+1-t=1; -1 -1
            }
            else
            {
                if ((yt == 0) && ((mt & 1) == 1)) { revy1 = false; }     //yqt=0;yqn+1-t=2; i -i
                if ((yt == 1) && ((mt & 1) == 0)) { continue; }          //yqt=1;yqn+1-t=0; -i i
            }
        }

        if (naltrevy) {  //odd xt=-yn+1-t,yt=xn+1-t  even xt=yn+1-t,yt=-xn+1-t   first violation xt=0
            //mt:xqt, xqn + 1 - t, yqn + 1 - t
            if ((t & 1) == 1) {//xqt yqn + 1 - t
                if ((mt == 0) || (mt == 2)) { naltrevy1 = false; }     //xqt=0;yqn+1-t=0; 
                if ((mt == 5) || (mt == 7)) { continue; }          //xqt=1;yqn+1-t=1; 
            }
            else {
                if ((mt == 1) || (mt == 3)) { naltrevy1 = false; }     //xqt=0;yqn+1-t=1; 
                if ((mt == 4) || (mt == 6)) { continue; }          //xqt=1;yqn+1-t=0; 
            }
        }
        if (naltconjrev) {
            if (((XP >> (n - t)) & 1) == 0)//re
            {
                if ((t & 1) == 1) {//xqt yqn + 1 - t
                    if ((mt == 0) || (mt == 2)) { naltconjrev1 = false; }     //xqt=0;yqn+1-t=0; 
                    if ((mt == 5) || (mt == 7)) { continue; }          //xqt=1;yqn+1-t=1; 
                }
                else {
                    if ((mt == 1) || (mt == 3)) { naltconjrev1 = false; }     //xqt=0;yqn+1-t=1; 
                    if ((mt == 4) || (mt == 6)) { continue; }          //xqt=1;yqn+1-t=0; 
                }
            }
            else//im
            {
                if ((t & 1) == 1) {//xqt yqn + 1 - t
                    if ((mt == 1) || (mt == 3)) { naltconjrev1 = false; }     //xqt=0;yqn+1-t=1; 
                    if ((mt == 4) || (mt == 6)) { continue; }          //xqt=1;yqn+1-t=0; 
                }
                else {
                    if ((mt == 0) || (mt == 2)) { naltconjrev1 = false; }     //xqt=0;yqn+1-t=0; 
                    if ((mt == 5) || (mt == 7)) { continue; }          //xqt=1;yqn+1-t=1; 
                }
            }
        }

        //bool swapxy1 = swapxy;
        if (swapxy) {
            if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                if (((mt >> 2) == 0) && (yt == 1)) { swapxy1 = false; }     //
                if (((mt >> 2) == 1) && (yt == 0)) { continue; }        //
            }
            else {//even      qx=-qy, first qx=qy,qx=0;
                if (((mt >> 2) == 0) && (yt == 0)) { swapxy1 = false; }     //
                if (((mt >> 2) == 1) && (yt == 1)) { continue; }        //
            }
        }
        //bool swaprevxy1 = swaprevxy;
        if (swaprevxy) {
            if (((XP >> (n - t)) & 1) == 0)//re
            {
                if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                    if (((mt >> 2) == 0) && (yt == 1)) { swaprevxy1 = false; }     //
                    if (((mt >> 2) == 1) && (yt == 0)) { continue; }        //
                }
                else {//even      qx=-qy, first qx=qy,qx=0;
                    if (((mt >> 2) == 0) && (yt == 0)) { swaprevxy1 = false; }     //
                    if (((mt >> 2) == 1) && (yt == 1)) { continue; }        //
                }
            }
            else//im
            {
                if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                    if (((mt >> 2) == 0) && (yt == 0)) { swaprevxy1 = false; }     //
                    if (((mt >> 2) == 1) && (yt == 1)) { continue; }        //
                }
                else {//even      qx=-qy, first qx=qy,qx=0;
                    if (((mt >> 2) == 0) && (yt == 1)) { swaprevxy1 = false; }     //
                    if (((mt >> 2) == 1) && (yt == 0)) { continue; }        //
                }
            }
        }
        /*
        if (swapxy) {//odd re xt=yt, im xt=-yt  even re xt=-yt, im xt=yt  first violation qxt=1
            //mt:xqt, xqn + 1 - t, yqn + 1 - t
            if ((t & 1) == 1) {//xqn + 1 - t yqn + 1 - t
                if (((XP >> (t - 1)) & 1) == 0){
                    if (((mt>>2)==0) && (yt==1)){ swapxy1 = false;}//xt=0  yt=1;
                    if (((mt >> 2) == 1) && (yt == 0)) { continue; }//xt=1  yt=0;
                }
                else {
                    if (((mt >> 2) == 0) && (yt == 0)) { swapxy1 = false; }//xt=0  yt=0;
                    if (((mt >> 2) == 1) && (yt == 1)) { continue; }//xt=1  yt=1;
                }
            }
            else {
                if (((XP >> (t - 1)) & 1) == 0) {
                    if (((mt >> 2) == 0) && (yt == 0)) { swapxy1 = false; }//xt=0  yt=0;
                    if (((mt >> 2) == 1) && (yt == 1)) { continue; }//xt=1  yt=1;
                }
                else {
                    if (((mt >> 2) == 0) && (yt == 1)) { swapxy1 = false; }//xt=0  yt=1;
                    if (((mt >> 2) == 1) && (yt == 0)) { continue; }//xt=1  yt=0;
                }
            }
        }
        */

        //XQ = XQ | (((m3 >> 2) & 1) << (n - 3));
        //XQt = XQ | ((mt & 4) << (n - t - 2));//set xqt
        //XQt = XQt | ((mt & 2) << (t - 2));//set xqn+1-t
        //YQt = YQ | ((mt & 1) << (t - 1));//set yqn+1-t
        //YQt = YQt | (yt << (n - t));//set Qyt
        XQt = XQ | ((mt & 4) << (n - t - 2)) | ((mt & 2) << (t - 2));;
        YQt = YQ | ((mt & 1) << (t - 1)) | (yt << (n - t));
        // qcx = (XQt >> (n - t)) ^ (XQt & m1);
        // qcy = (YQt >> (n - t)) ^ (YQt & m1);
        // if (((countOnes(qcx & (~P[t][0])) + countOnes(qcy & (~P[t][1]))) == PSr[t]) && ((countOnes((qcx ^ (XP & m1)) & P[t][0]) + countOnes((qcy ^ (YP & m1)) & P[t][1])) == PSi[t])) {
        qcx = (XQt >> (n - t)) ^ XQt;
        qcy = (YQt >> (n - t)) ^ YQt;
        if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1]))) == PSr[t]) &&
            (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1]))) == PSi[t])) {
        //if ((__popcnt64(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1])) == PSr[t]) && (__popcnt64(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1])) == PSi[t])) {
            //if (((__popcnt(qcx & nP[t][0]) + __popcnt(qcy & nP[t][1])) == PSr[t]) && ((__popcnt((qcx ^ XP) & P[t][0]) + __popcnt((qcy ^ YP) & P[t][1])) == PSi[t])) {
            if (t < n / 2) {
                if (revy1 || revx1 || revxy1 || swapxy1 || swaprevxy1 || naltrevy1 || naltconjrev1) {
                    searchrev(XP, YP, XQt, YQt, qm, P, nP, PSr, PSi, t + 1, ipos, revx1, revy1, revxy1, swapxy1, swaprevxy1, naltrevy1, naltconjrev1);

                }
                else {
                    search(XP, YP, XQt, YQt, qm, P, nP, PSr, PSi, t + 1, ipos);
                }
            }
            else {

                bool flag = true;
                for (int j = n / 2 + 1; j < n; j++) {
                    //m2 = m >> (n - j);
                    //qcx = (XQt >> (n - j)) ^ (XQt & m2);
                    //qcy = (YQt >> (n - j)) ^ (YQt & m2);
                    qcx = (XQt >> (n - j)) ^ XQt;
                    qcy = (YQt >> (n - j)) ^ YQt;
                    //if (((countOnes(qcx & (~P[j][0])) + countOnes(qcy & (~P[j][1]))) != PSr[j]) || ((countOnes((qcx ^ (XP & m2)) & P[j][0]) + countOnes((qcy ^ (YP & m2)) & P[j][1])) != PSi[j])) {
                    //if ((__popcnt64(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1])) != PSr[j]) || (__popcnt64(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1])) != PSi[j])) {
                    if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1]))) != PSr[j]) ||
                            (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1]))) != PSi[j])) {
                        //if (((__popcnt(qcx & nP[j][0]) + __popcnt(qcy & nP[j][1])) != PSr[j]) || ((__popcnt((qcx ^ XP) & P[j][0]) + __popcnt((qcy ^ YP) & P[j][1])) != PSi[j])) {
                        flag = false;
                        break;
                    }
                }
                if (flag) {
                bool flag1 = true; 
                bool flag2 = true;
                if (swapxy1) {
                    for (int j = n / 2 + 1; j <= n; j++) {
                        if (j & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                            if (((XQ >> (n - j)) & 1) != ((YQ >> (n - j)) & 1)) { 
                            if(((XQ >> (n - j)) & 1)==1) {flag1 = false;}
                            break;
                            }
                        }
                        else {//even      qx=-qy, first qx=qy,qx=0;
                            if (((XQ >> (n - j)) & 1) == ((YQ >> (n - j)) & 1)) { 
                            if(((XQ >> (n - j)) & 1)==1) {flag1 = false;}
                            break;
                            }
                        }
                    }
                }
                
                if (swaprevxy1) {
                    for (int j = n / 2 + 1; j <= n; j++) {
                        if (((XP >> (n - j)) & 1) == 0)//re
                        {
                            if (j & 1) {//odd      qx=qy, first qx=-qy,qx=0;
                                if (((XQ >> (n - j)) & 1) != ((YQ >> (n - j)) & 1)) { 
                                if(((XQ >> (n - j)) & 1)==1) {flag2 = false;} 
                                break;
                                }
                            }
                            else {//even      qx=-qy, first qx=qy,qx=0;
                                if (((XQ >> (n - j)) & 1) == ((YQ >> (n - j)) & 1)) { 
                                if(((XQ >> (n - j)) & 1)==1) {flag2 = false;} 
                                break;
                                }
                            }
                        }
                        else//im
                        {
                            if (j & 1) { //odd      qx=qy, first qx=qy,qx=0;
                                if (((XQ >> (n - j)) & 1) == ((YQ >> (n - j)) & 1)) {
                                if(((XQ >> (n - j)) & 1)==1) {flag2 = false;}
                                break;
                                }
                            }
                            else {//even      qx=-qy, first qx=-qy,qx=0;
                                if (((XQ >> (n - j)) & 1) != ((YQ >> (n - j)) & 1)) {
                                if(((XQ >> (n - j)) & 1)==1) {flag2 = false;}
                                break;
                                }
                            }
                        }
                    }
                }
                
                if (flag1 && flag2){
                    cntgood.fetch_add(1, std::memory_order_relaxed);
                    if (XP == YP) cntxpypeq.fetch_add(1, std::memory_order_relaxed);
                    //std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
                    //std::cout << "ipos: " << ipos <<  std::endl;
                    #pragma omp critical(good_results_push)
                    {
                        good_results.push_back({ XP, XQt, YP, YQt,qm });
                    }
                    /*
                    std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
                    std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    std::cout << "xq: " << std::bitset<n>(XQt) << std::endl;
                    std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                    std::cout << "yq: " << std::bitset<n>(YQt) << std::endl;
                    std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                    */
                    }
                }
            }
        }

    }
    //}
}


void searchnrev(uint32_t& XP, uint32_t& YP, uint32_t& XQ, uint32_t& YQ, uint32_t& qm, uint32_t(&P)[n][2], uint32_t(&nP)[n][2], int(&PSr)[n], int(&PSi)[n], int t, int& ipos, bool swapxy, bool swaprevxy) {
    uint32_t qcx, qcy;
    //uint32_t m1 = m >> (n - t);
    uint32_t XQt, YQt, yt;
    //bool swapxy1;
    int num;
    //if (t == ipos) { num = 4; }
    //else { num = 8; }
    //if ((t == 2) && (XP == YP)) { num = 4; }
    //else { num = 8; }
    for (uint32_t mt = 0; mt < 8; mt++) {//set qxt,qyt,qxn+1-t,qyn+1-t  mt:xqt,xqn+1-t,yqn+1-t
        if ((t == ipos) && (((mt >> 2) & 1) == 1)) continue;
        if ((t == (n + 1 - ipos)) && (((mt >> 1) & 1) == 1)) continue;
        yt = ((qm >> (t - 1)) & 1) ^ ((mt & 4) >> 2) ^ ((mt & 2) >> 1) ^ (mt & 1);//yqt
        bool swapxy1 = swapxy;
        if (swapxy) {
            if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                if ((((mt & 4) >> 2) == 0) && (yt == 1)) { swapxy1 = false; }     //
                if ((((mt & 4) >> 2) == 1) && (yt == 0)) { continue; }        //
            }
            else {//even      qx=-qy, first qx=qy,qx=0;
                if ((((mt & 4) >> 2) == 0) && (yt == 0)) { swapxy1 = false; }     //
                if ((((mt & 4) >> 2) == 1) && (yt == 1)) { continue; }        //
            }
        }
        bool swaprevxy1 = swaprevxy;
        if (swaprevxy) {
            if (((XP >> (n - t)) & 1) == 0)//re
            {
                if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                    if ((((mt & 4) >> 2) == 0) && (yt == 1)) { swaprevxy1 = false; }     //
                    if ((((mt & 4) >> 2) == 1) && (yt == 0)) { continue; }        //
                }
                else {//even      qx=-qy, first qx=qy,qx=0;
                    if ((((mt & 4) >> 2) == 0) && (yt == 0)) { swaprevxy1 = false; }     //
                    if ((((mt & 4) >> 2) == 1) && (yt == 1)) { continue; }        //
                }
            }
            else//im
            {
                if (t & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                    if ((((mt & 4) >> 2) == 0) && (yt == 0)) { swaprevxy1 = false; }     //
                    if ((((mt & 4) >> 2) == 1) && (yt == 1)) { continue; }        //
                }
                else {//even      qx=-qy, first qx=qy,qx=0;
                    if ((((mt & 4) >> 2) == 0) && (yt == 1)) { swaprevxy1 = false; }     //
                    if ((((mt & 4) >> 2) == 1) && (yt == 0)) { continue; }        //
                }
            }
        }
 
         //XQ = XQ | (((m3 >> 2) & 1) << (n - 3));
         //XQt = XQ | ((mt & 4) << (n - t - 2));//set xqt
         //XQt = XQt | ((mt & 2) << (t - 2));//set xqn+1-t
         //YQt = YQ | ((mt & 1) << (t - 1));//set yqn+1-t
         //YQt = YQt | (yt << (n - t));//set Qyt

        XQt = XQ | ((mt & 4) << (n - t - 2)) | ((mt & 2) << (t - 2));
        YQt = YQ | ((mt & 1) << (t - 1)) | (yt << (n - t));
        // qcx = (XQt >> (n - t)) ^ (XQt & m1);
        // qcy = (YQt >> (n - t)) ^ (YQt & m1);
        // if (((countOnes(qcx & (~P[t][0])) + countOnes(qcy & (~P[t][1]))) == PSr[t]) && ((countOnes((qcx ^ (XP & m1)) & P[t][0]) + countOnes((qcy ^ (YP & m1)) & P[t][1])) == PSi[t])) {
        qcx = (XQt >> (n - t)) ^ XQt;
        qcy = (YQt >> (n - t)) ^ YQt;
        if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1]))) == PSr[t]) &&
            (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1]))) == PSi[t])) {
        //if ((__popcnt64(((uint64_t)(qcx & nP[t][0]) << 32) | (qcy & nP[t][1])) == PSr[t]) && (__popcnt64(((uint64_t)((qcx ^ XP) & P[t][0]) << 32) | ((qcy ^ YP) & P[t][1])) == PSi[t])) {
            //if (((__popcnt(qcx & nP[t][0]) + __popcnt(qcy & nP[t][1])) == PSr[t]) && ((__popcnt((qcx ^ XP) & P[t][0]) + __popcnt((qcy ^ YP) & P[t][1])) == PSi[t])) {
            if (t < n / 2) {
                if (swaprevxy1 || swapxy1) { searchnrev(XP, YP, XQt, YQt, qm, P, nP, PSr, PSi, t + 1, ipos, swapxy1, swaprevxy1); }
                else { search(XP, YP, XQt, YQt, qm, P, nP, PSr, PSi, t + 1, ipos); }
            }
            else {

                bool flag = true;
                for (int j = n / 2 + 1; j < n; j++) {
                    //m2 = m >> (n - j);
                    //qcx = (XQt >> (n - j)) ^ (XQt & m2);
                    //qcy = (YQt >> (n - j)) ^ (YQt & m2);
                    qcx = (XQt >> (n - j)) ^ XQt;
                    qcy = (YQt >> (n - j)) ^ YQt;
                    //if (((countOnes(qcx & (~P[j][0])) + countOnes(qcy & (~P[j][1]))) != PSr[j]) || ((countOnes((qcx ^ (XP & m2)) & P[j][0]) + countOnes((qcy ^ (YP & m2)) & P[j][1])) != PSi[j])) {
                    if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1]))) != PSr[j]) ||
                        (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1]))) != PSi[j])) {
                    //if ((__popcnt64(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1])) != PSr[j]) || (__popcnt64(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1])) != PSi[j])) {
                        //if (((__popcnt(qcx & nP[j][0]) + __popcnt(qcy & nP[j][1])) != PSr[j]) || ((__popcnt((qcx ^ XP) & P[j][0]) + __popcnt((qcy ^ YP) & P[j][1])) != PSi[j])) {
                        flag = false;
                        break;
                    }
                }
                if (flag) {
                bool flag1 = true; 
                bool flag2 = true;
                if (swapxy1) {
                    for (int j = n / 2 + 1; j <= n; j++) {
                        if (j & 1) { //odd      qx=qy, first qx=-qy,qx=0;
                            if (((XQt >> (n - j)) & 1) != ((YQt >> (n - j)) & 1)) { 
                            if(((XQt >> (n - j)) & 1)==1) {flag1 = false;}
                            break;
                            }
                        }
                        else {//even      qx=-qy, first qx=qy,qx=0;
                            if (((XQt >> (n - j)) & 1) == ((YQt >> (n - j)) & 1)) { 
                            if(((XQt >> (n - j)) & 1)==1) {flag1 = false;}
                            break;
                            }
                        }
                    }
                }
                
                if (swaprevxy1) {
                    for (int j = n / 2 + 1; j <= n; j++) {
                        if (((XP >> (n - j)) & 1) == 0)//re
                        {
                            if (j & 1) {//odd      qx=qy, first qx=-qy,qx=0;
                                if (((XQt >> (n - j)) & 1) != ((YQt >> (n - j)) & 1)) { 
                                if(((XQt >> (n - j)) & 1)==1) {flag2 = false;} 
                                break;
                                }
                            }
                            else {//even      qx=-qy, first qx=qy,qx=0;
                                if (((XQt >> (n - j)) & 1) == ((YQt >> (n - j)) & 1)) { 
                                if(((XQt >> (n - j)) & 1)==1) {flag2 = false;} 
                                break;
                                }
                            }
                        }
                        else//im
                        {
                            if (j & 1) { //odd      qx=qy, first qx=qy,qx=0;
                                if (((XQt >> (n - j)) & 1) == ((YQt >> (n - j)) & 1)) {
                                if(((XQt >> (n - j)) & 1)==1) {flag2 = false;}
                                break;
                                }
                            }
                            else {//even      qx=-qy, first qx=-qy,qx=0;
                                if (((XQt >> (n - j)) & 1) != ((YQt >> (n - j)) & 1)) {
                                if(((XQt >> (n - j)) & 1)==1) {flag2 = false;}
                                break;
                                }
                            }
                        }
                    }
                }
                
                if (flag1 && flag2){
                    cntgood.fetch_add(1, std::memory_order_relaxed);
                    if (XP == YP) cntxpypeq.fetch_add(1, std::memory_order_relaxed);
                    //std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
                    //std::cout << "ipos: " << ipos <<  std::endl;
                    #pragma omp critical(good_results_push)
                    {
                        good_results.push_back({ XP, XQt, YP, YQt,qm });
                    }
                    /*
                    std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
                    std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    std::cout << "xq: " << std::bitset<n>(XQt) << std::endl;
                    std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                    std::cout << "yq: " << std::bitset<n>(YQt) << std::endl;
                    std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                    */
                    }
                }
            }
        }
    }
    //}
}


void generateXPYP(uint32_t& XP, int& revpos, bool& revx) {
    //const uint32_t my0 = pow(2, (n / 2)) - 1;
    //const uint32_t my1 = pow(2, (n / 2 - 1)) - 1;
    //const uint32_t my2 = pow(2, (n / 2 - 2)) - 1;
    uint32_t YP, yt;
    uint32_t P[n][2];
    uint32_t nP[n][2];
    uint32_t XQ, YQ, qt, qm;
    //bool revy;
    //cntXP.fetch_add(1, std::memory_order_relaxed);
    int PSr[n] = { 0 };
    int PSi[n] = { 0 };
    bool flag;
    //if ((std::popcount(XP) & 1) == 0) {
    //if ((std::popcount(static_cast<unsigned long long>(XP)) & 1) == 0) {//only for 4|n
    //cntXP1.fetch_add(1, std::memory_order_relaxed);
    //if ((__popcnt(XP) & 1) == 0) {
        uint32_t cx = (XP >> (n / 2)) ^ (reverseBits(XP & my0));
        //revy = revx;
        for (int k = 1; k <= n / 2 - 1; k++) {
            P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
            P[k][0] = (XP >> (n - k)) ^ (XP & (m >> (n - k)));
        }
        if (revx) {
            //for (uint32_t ky = 0; ky <= my1; ky++) {
            //for (uint32_t ky = 0; ky <= (XP>>(n/2)); ky++) {
            for (uint32_t ky = (XP >> (n / 2)); ky <= my1; ky++) {

                YP = (reverseBits(cx ^ ky)) | (ky << (n / 2));
                if (YP >= XP) {
                    //cntXP1.fetch_add(1, std::memory_order_relaxed);
                    flag = true;
                    for (int k = 1; k <= n / 2 - 1; k++) {
                        //P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
                        P[n - k][1] = (YP >> k) ^ (YP & (m >> k));
                        //P[k][0] = (XP >> (n - k)) ^ (XP & (m >> (n - k)));
                        P[k][1] = (YP >> (n - k)) ^ (YP & (m >> (n - k)));
                        //PSi[k] = (__popcnt(P[k][0]) + __popcnt(P[k][1])) >> 1;
                        //PSi[k] = __popcnt64(((uint64_t)P[k][0] << 32) | P[k][1]) >> 1;
                        //PSi[n - k] = __popcnt64(((uint64_t)P[n - k][0] << 32) | P[n - k][1]) >> 1;
                        PSi[k] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[k][0] << 32) | P[k][1])) >> 1;
                        PSi[n - k] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[n - k][0] << 32) | P[n - k][1])) >> 1;
                        if ((PSi[k] & 1) != (PSi[n - k] & 1)) {//mod 2
                            flag = false;
                            break;
                        }
                    }

                    if (flag) {
                        cnt.fetch_add(1, std::memory_order_relaxed);

                        P[n / 2][0] = (XP >> (n / 2)) ^ (XP & (m >> (n / 2)));
                        P[n / 2][1] = (YP >> (n / 2)) ^ (YP & (m >> (n / 2)));
                        //PSi[n / 2] = (__popcnt(P[n / 2][0]) + __popcnt(P[n / 2][1])) >> 1;
                        PSi[n / 2] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[n / 2][0] << 32) | P[n / 2][1])) >> 1;
                        //PSi[n / 2] = __popcnt64(((uint64_t)P[n / 2][0] << 32) | P[n / 2][1]) >> 1;
                        //PSr[n / 2] = n / 2 - PSi[n / 2];
                        for (int k = 1; k <= n - 1; k++) {
                            PSr[k] = k - PSi[k];
                            nP[k][0] = (~P[k][0]) & (m >> (n - k));
                            nP[k][1] = (~P[k][1]) & (m >> (n - k));
                        }
                        //std::cout << "cnt: " << cnt << std::endl;
                        //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;

                        uint64_t t1, t2;
                        uint64_t Q[2 * n - 3] = { 0 };

                        uint64_t Qg[2 * n - 3] = { 0 };
                        int t3;
                        for (int k = 2; k <= n - 1; k++) {
                            t1 = (nP[k][0] << (n - k)) ^ nP[k][0];
                            t2 = (nP[k][1] << (n - k)) ^ nP[k][1];
                            //const uint32_t m = pow(2, n) - 1;
                            //const uint32_t mq = pow(2, n - 1) - 2;

                            Q[2 * k - 3] = ((t1 & mq) << (n - 2)) | (t2 & mq) | ((PSr[k] & 1) ^ (t2 & 1));  //Qx1=qy1=qxn=0;qyn=1

                            t1 = (P[k][0] << (n - k)) ^ P[k][0];
                            t2 = (P[k][1] << (n - k)) ^ P[k][1];
                            //t3 = __popcnt((XP & (m >> (n - k))) & P[k][0]) + __popcnt((YP & (m >> (n - k))) & P[k][1]) + PSi[k];
                            t3 = std::popcount(static_cast<unsigned>((XP & (m >> (n - k))) & P[k][0])) +
                                std::popcount(static_cast<unsigned>((YP & (m >> (n - k))) & P[k][1])) +PSi[k];
                            Q[2 * k - 2] = ((t1 & mq) << (n - 2)) | (t2 & mq) | ((t3 & 1) ^ (t2 & 1));;

                        }

                        int rank = 0;
                        int range = 2 * n - 4;
                        uint64_t R = 0;
                        uint64_t temp;
                        bool solution = true;
                        for (int k1 = 1; k1 <= 2 * n - 4; k1++) {//qyn-1,...,qy2,qxn-1,...,qx2
                            int kt = 0;
                            for (int k2 = rank + 1; k2 <= range; k2++) {//find first eq with Coefficient k1=1
                                if (((Q[k2] >> 1) & (~(Q[k2] >> 1) + 1)) & (m1 << (k1 - 1))) {
                                    temp = Q[rank + 1]; Q[rank + 1] = Q[k2]; Q[k2] = temp;
                                    kt = k2;  rank = rank + 1;
                                    break;
                                }
                            }
                            if (kt != 0) {
                                for (int k2 = rank + 1; k2 <= range; k2++) {
                                    if (Q[k2] == 0) {
                                        Q[k2] = Q[range];
                                        range = range - 1;
                                    }
                                    if (Q[k2] & (m1 << k1)) {
                                        Q[k2] = Q[k2] ^ Q[rank];
                                        if (Q[k2] == 1) { solution = false; rank = 0; break; }
                                    }
                                }
                            }
                            else { R = R | (m1 << (k1 - 1)); }
                            if (!solution) { break; }

                        }

                        if (solution) {

                            rank_r[rank].fetch_add(1, std::memory_order_relaxed);
                            cnt1.fetch_add(1, std::memory_order_relaxed);
                            //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank  << std::endl;
                            cnt2.fetch_add(1, std::memory_order_relaxed);
                            int ipos;
                            /*
                            for (int k = 1; k <= n; k++) { //first i postion for XP
                                if (((XP >> (n - k)) & 1) == 1) {
                                    ipos = k;
                                    break;

                                }
                            }
                            */
                            if (XP > 0)
                            ipos = n - 31 + static_cast<int>(std::countl_zero(XP));
                            else ipos = 0;
                            
                            XQ = 0; YQ = 1;
                            qt = 0;
                            qm = 0;
                            qt = qt | (PSr[1] & 1);
                            for (int k = 2; k <= n / 2; k++) {
                                qt = qt | (((PSr[k] & 1) ^ (PSr[k - 1] & 1)) << (k - 1));
                            }
                            for (int k = 1; k <= n / 2; k++) {
                                qm = qm | (((((qt >> (k - 1)) & 1) + ((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((XP >> (n - k)) & 1) + ((YP >> (n - k)) & 1)) >> 1)) & 1) << (k - 1));
                            }

                            //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "revx" <<revx << "revy" << revy << std::endl;
                            bool swapxy, swaprevxy, naltrevy, naltconjrev, revy, revxy;
                            revy = revx; revxy = revx;
                            if (XP == YP) { swapxy = 1; swaprevxy = 1;  naltrevy = 1; naltconjrev = 1; cnteq.fetch_add(1, std::memory_order_relaxed);  }
                            else { swapxy = 0; swaprevxy = 0; naltrevy = 0; naltconjrev = 0; }
                            //if (swapxy && revx) { naltrevy = 1; }
                            //else { naltrevy = 0; }
                            searchrev(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, ipos, revx, revy, revxy, swapxy, swaprevxy, naltrevy, naltconjrev);

                            //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 4>(R) << std::endl;
                            //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                            //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                            //std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                            //std::cout << "qt: " << std::bitset<n>(qm) << std::endl;
                            //uint32_t XQt, YQt, qcx, qcy;
                            //search1(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, cnt, revx, revy);
                        }
                    }
                }
            }
        }
        else {
            cntXP1.fetch_add(1, std::memory_order_relaxed);
            uint32_t crev2 = my0 >> revpos;
            //uint32_t crev1 = ~crev2;
            //(((XP >> (n / 2))& crev1)<<1) | (((XP >> (n / 2)) >> (n / 2))& crev2)

            //for (uint32_t ky = 0; ky <= my2; ky++) {
            for (uint32_t ky = ((((XP >> (n / 2)) & ~crev2) >> 1) | ((XP >> (n / 2)) & crev2)); ky <= my2; ky++) {
                //for (uint32_t ky = 0; ky <= ((((XP >> (n / 2)) & crev1) << 1) | ((XP >> (n / 2)) & crev2)); ky++) {
                    //yt = ((ky >> (n / 2 - revpos)) << (n / 2 - revpos + 1)) | (ky & (my0 >> revpos));
                yt = ((ky & ~crev2) << 1) | (ky & crev2);
                YP = (reverseBits(cx ^ yt)) | (yt << (n / 2));
                if (YP >= XP) {
                    cntXPYP.fetch_add(1, std::memory_order_relaxed);
                    flag = true;
                    for (int k = 1; k <= n / 2 - 1; k++) {
                        //P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
                        P[n - k][1] = (YP >> k) ^ (YP & (m >> k));
                        //P[k][0] = (XP >> (n - k)) ^ (XP & (m >> (n - k)));
                        P[k][1] = (YP >> (n - k)) ^ (YP & (m >> (n - k)));
                        //PSi[k] = (__popcnt(P[k][0]) + __popcnt(P[k][1])) >> 1;
                        //PSi[k] = __popcnt64(((uint64_t)P[k][0] << 32) | P[k][1]) >> 1;
                        //PSi[n - k] = __popcnt64(((uint64_t)P[n - k][0] << 32) | P[n - k][1]) >> 1;
                        PSi[k] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[k][0] << 32) | P[k][1])) >> 1;
                        PSi[n - k] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[n - k][0] << 32) | P[n - k][1])) >> 1;

                        //PSr[k] = k - PSi[k];
                        //PSi[n - k] = (__popcnt(P[n - k][0]) + __popcnt(P[n - k][1])) >> 1;

                        //PSr[n - k] = n - k - PSi[n - k];
                        if ((PSi[k] & 1) != (PSi[n - k] & 1)) {//mod 2
                            flag = false;
                            break;
                        }
                    }

                    if (flag) {
                        cnt.fetch_add(1, std::memory_order_relaxed);

                        P[n / 2][0] = (XP >> (n / 2)) ^ (XP & (m >> (n / 2)));
                        P[n / 2][1] = (YP >> (n / 2)) ^ (YP & (m >> (n / 2)));
                        //PSi[n / 2] = (__popcnt(P[n / 2][0]) + __popcnt(P[n / 2][1])) >> 1;
                        //PSi[n / 2] = __popcnt64(((uint64_t)P[n / 2][0] << 32) | P[n / 2][1]) >> 1;
                        PSi[n / 2] = std::popcount(static_cast<unsigned long long>(((uint64_t)P[n / 2][0] << 32) | P[n / 2][1])) >> 1;
                        //PSr[n / 2] = n / 2 - PSi[n / 2];
                        for (int k = 1; k <= n - 1; k++) {
                            PSr[k] = k - PSi[k];
                            nP[k][0] = (~P[k][0]) & (m >> (n - k));
                            nP[k][1] = (~P[k][1]) & (m >> (n - k));
                        }

                        uint64_t t1, t2, t3;
                        uint64_t Q[2 * n - 3] = { 0 };
                        //uint64_t tt1, tt2,tt3;
                        uint64_t Qg[2 * n - 3] = { 0 };
                        //uint64_t t3;

                        for (int k = 2; k <= n - 1; k++) {
                            t1 = (nP[k][0] << (n - k)) ^ nP[k][0];
                            t2 = (nP[k][1] << (n - k)) ^ nP[k][1];
                            //const uint32_t m = pow(2, n) - 1;
                            //const uint32_t mq = pow(2, n - 1) - 2;

                            Q[2 * k - 3] = ((t1 & mq) << (n - 2)) | (t2 & mq) | ((PSr[k] & 1) ^ (t2 & 1));  //Qx1=qy1=qxn=0;qyn=1

                            t1 = (P[k][0] << (n - k)) ^ P[k][0];
                            t2 = (P[k][1] << (n - k)) ^ P[k][1];
                            //t3 = __popcnt((XP & (m >> (n - k))) & P[k][0]) + __popcnt((YP & (m >> (n - k))) & P[k][1]) + PSi[k];
                            t3 = std::popcount(static_cast<unsigned>((XP & (m >> (n - k))) & P[k][0])) +
                                std::popcount(static_cast<unsigned>((YP & (m >> (n - k))) & P[k][1])) +PSi[k];
                            Q[2 * k - 2] = ((t1 & mq) << (n - 2)) | (t2 & mq) | ((t3 & 1) ^ (t2 & 1));;

                        }
                        int rank = 0;
                        int range = 2 * n - 4;
                        uint64_t R = 0;
                        uint64_t temp;
                        bool solution = true;
                        for (int k1 = 1; k1 <= 2 * n - 4; k1++) {//qyn-1,...,qy2,qxn-1,...,qx2
                            int kt = 0;
                            for (int k2 = rank + 1; k2 <= range; k2++) {//find first eq with Coefficient k1=1
                                if (((Q[k2] >> 1) & (~(Q[k2] >> 1) + 1)) & (m1 << (k1 - 1))) {
                                    temp = Q[rank + 1]; Q[rank + 1] = Q[k2]; Q[k2] = temp;
                                    kt = k2;  rank = rank + 1;
                                    break;
                                }
                            }
                            if (kt != 0) {
                                for (int k2 = rank + 1; k2 <= range; k2++) {
                                    if (Q[k2] == 0) {
                                        Q[k2] = Q[range];
                                        range = range - 1;
                                    }
                                    if (Q[k2] & (m1 << k1)) {
                                        Q[k2] = Q[k2] ^ Q[rank];
                                        if (Q[k2] == 1) { solution = false; rank = 0; break; }
                                    }
                                }
                            }
                            else { R = R | (m1 << (k1 - 1)); }
                            if (!solution) { break; }

                        }

                        if (solution) {

                            rank_r[rank].fetch_add(1, std::memory_order_relaxed);
                            cnt1.fetch_add(1, std::memory_order_relaxed);
                            
                            int ipos;
                            /*
                            for (int k = 1; k <= n; k++) { //first i postion for XP
                                if (((XP >> (n - k)) & 1) == 1) {
                                    //if (((XP >> (k - 1)) & 1) == 1) {
                                    ipos = k;
                                    break;

                                }
                            }
                            */
                            
                            if (XP > 0)
                            ipos = n - 31 + static_cast<int>(std::countl_zero(XP));
                            else ipos = 0;

                            XQ = 0; YQ = 1;
                            qt = 0;
                            qm = 0;
                            qt = qt | (PSr[1] & 1);
                            for (int k = 2; k <= n / 2; k++) {
                                qt = qt | (((PSr[k] & 1) ^ (PSr[k - 1] & 1)) << (k - 1));
                            }
                            for (int k = 1; k <= n / 2; k++) {
                                qm = qm | (((((qt >> (k - 1)) & 1) + ((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((XP >> (n - k)) & 1) + ((YP >> (n - k)) & 1)) >> 1)) & 1) << (k - 1));
                            }

                            //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "revx" <<revx << "revy" << revy << std::endl;
                            //bool swapxy,swaprevxy;
                            if (XP == YP) {
                                bool swapxy = 1;
                                bool swaprevxy = 1;
                                cnteq.fetch_add(1, std::memory_order_relaxed); 
                                searchnrev(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, ipos, swapxy, swaprevxy);
                            }
                            else {
                                search(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, ipos);
                            }
                        }
                    }
                }
            }
        }
   // }
}
/*
void generateXP1(uint32_t& XP, int t, int& revpos, bool& revx) {
    uint32_t XP1;
    if (t == n / 2) {
        //cout << std::bitset<n>(XP) << endl;
        generateXPYP(XP, revpos, revx);
        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);
        XP1 = XP | (1 << (t - 1));
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);
        XP1 = XP | (1 << (n - t));
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);
    }
    else {
        generateXP1(XP, t + 1, revpos, revx);//0 0
        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));
        generateXP1(XP1, t + 1, revpos, revx);//1 1
        XP1 = XP | (1 << (t - 1));
        generateXP1(XP1, t + 1, revpos, revx);//0 1
        XP1 = XP | (1 << (n - t));
        generateXP1(XP1, t + 1, revpos, revx);//1 0
    }
}
*/

void generateXP1(uint32_t& XP, int t, int& revpos, bool& revx) {
    uint32_t XP1;
    for (uint32_t k = 0; k < ((1 << (n - 2 * t + 2))); k++) {
        XP1 = XP | (k << (t - 1));
        generateXPYP(XP1, revpos, revx);
    }

}


void generateXP(uint32_t& XP, int t, int& revpos, bool& revx) {
    uint32_t XP1;
    if (t == n / 2) {

        //cout << std::bitset<n>(XP) << endl;
        generateXPYP(XP, revpos, revx);//0  0

        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));//1  1
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);

        //XP1 = XP | (1 << (n - t));
        XP1 = XP | (1 << (t - 1));//0  1
        revpos = t; revx = 0;
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);
        revpos = 0; revx = 1;
        //XP1 = XP | (1 << (n - t));
        //cout << std::bitset<n>(XP1) << endl;
        //generateXPYP(XP1, revpos, revx);
    }
    else {

        generateXP(XP, t + 1, revpos, revx);//0 0

        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));
        generateXP(XP1, t + 1, revpos, revx);//1 1


        XP1 = XP | (1 << (t - 1));
        //XP1 = XP | (1 << (n - t));
        revpos = t; revx = 0;
        generateXP1(XP1, t + 1, revpos, revx);//1 0
        revpos = 0; revx = 1;
    }

}

void FXP(const XPRecord& record) {
    // 读取第 k 组数据
    std::uint32_t XP = record.XP;
    int revpos = record.revpos;
    bool revx = record.revx;

    //std::cout << "XP = " << std::bitset<n>(XP)<< ", revpos = " << revpos<< ", revx = " << std::boolalpha << revx << '\n';

    // 在这里使用 XP、revpos、revx 进行后续计算
    if (revx == 1) { generateXP(XP, l + 1, revpos, revx); }
    else { generateXP1(XP, l + 1, revpos, revx); }

}

void preXP(uint32_t XP, int t, int revpos, bool revx) {
    uint32_t XP1;
    if (t == l + 1) {
        A.push_back(XPRecord{ XP,revpos,revx });
        cntpre++;
    }
    else {

        preXP(XP, t + 1, revpos, revx);//0 0

        XP1 = XP | (m1 << (t - 1)) | (m1 << (n - t));
        preXP(XP1, t + 1, revpos, revx);//1 1

        if (revx == 0) {
            XP1 = XP | (m1 << (n - t));
            preXP(XP1, t + 1, revpos, revx);//1  0
        }

        XP1 = XP | (m1 << (t - 1));
        //    revpos = t; revx = 0;
        if (revx == 0) {preXP(XP1, t + 1, revpos, 0);//0  1
        }
        else {
        preXP(XP1, t + 1, t, 0);//0  1
        }
        //    revpos = 0; revx = 1;

    }
}




int main() {


    static std::ofstream g_log(std::string("cgolay_n_") + std::to_string(n) + ".log");
    //static std::ofstream g_log("cgolay10.log");
    std::cout.rdbuf(g_log.rdbuf());

    uint32_t XP;
    bool revx;
    int revpos;
    XP = 0; revpos = 0; revx = 1;
    preXP(XP, 2, revpos, revx);//00 00

    cout << "cntpre=: " << cntpre << endl;
    // 记录开始时间
    auto start = std::chrono::high_resolution_clock::now();
    {
    #pragma omp parallel for num_threads(512) schedule(dynamic, 1)  
        for (int k = 0; k < A.size(); ++k) {
            FXP(A[k]);
        }
    }
    // 记录结束时间
    auto end = std::chrono::high_resolution_clock::now();
    // 计算持续时间
   // auto duration_hours = std::chrono::duration_cast<std::chrono::hours>(end - start);
    // 输出运行时间

   // std::cout << "程序运行时间：" << duration_hours.count() << " 小时" << std::endl;

    // 获取总纳秒数
    auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
    auto total_seconds = duration_ns.count() / 1'000'000'000.0;

    // 计算小时、分钟、秒
    int hours = static_cast<int>(total_seconds) / 3600;
    int minutes = (static_cast<int>(total_seconds) % 3600) / 60;
    double seconds = total_seconds - hours * 3600 - minutes * 60;

    std::cout << "running time:" << hours << "hours "
        << minutes << "minutes "
        << std::fixed << std::setprecision(3) << seconds << "seconds" << std::endl;

    // 或者直接显示总小时数（包含小数）
    double total_hours = total_seconds / 3600.0;
    std::cout << "running time:" << std::fixed << std::setprecision(6)
        << total_hours << " hour" << std::endl;


    //cout << "cntXP=: " << cntXP << "cntXP1=: " << cntXP1 << "cntXPYP=: " << cntXPYP <<  endl;

    cout << "cnt=: " << cnt << "cnt1=: " << cnt1 << "cnt2=: " << cnt2 << "cnteq=" << cnteq << endl;
    cout << "cntgood=: " << cntgood << "cntxpypeq " << cntxpypeq << endl;
    for (int k = 1; k < 2 * n; k++)
        cout << "rank=: " << k << "ranknum=: " << rank_r[k] << endl;



    for (std::size_t i = 0; i < good_results.size(); ++i) {
        const auto& r = good_results[i];

        std::cout << "cntgood: " << i + 1 << '\n'
            << "xz: " << std::bitset<n>(r.XP) << '\n'
            << "xq: " << std::bitset<n>(r.XQ) << '\n'
            << "yz: " << std::bitset<n>(r.YP) << '\n'
            << "yq: " << std::bitset<n>(r.YQ) << '\n'
            << "qm: " << std::bitset<n>(r.qm) << '\n';
    }
    //ltm = std::localtime(&now);
    //std::cout << "time:" << 1900 + ltm->tm_year << ":" << 1 + ltm->tm_mon << ":" << ltm->tm_mday << ":" << ltm->tm_hour << ":" << ltm->tm_min << ":" << ltm->tm_sec << std::endl;
}





