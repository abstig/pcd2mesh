#include "ros/ros.h"
#include "std_msgs/String.h"
#include "iostream"
#include "sstream"
#include "pcl/point_cloud.h"
#include "pcl/point_types.h"
#include "pcl_conversions/pcl_conversions.h"
#include "pcl/io/pcd_io.h"
#include "pcl/search/kdtree.h"
#include "pcl/io/ply_io.h"
#include "vector"
#include "chrono"

//贪婪三角化
#include "pcl/features/normal_3d.h"
#include "pcl/surface/gp3.h"

//最小二乘平滑处理
// #include "pcl/kdtree/kdtree_flann.h"早期的kdtree，已经有点不兼容了，不使用
#include "pcl/surface/mls.h"
#include "pcl/search/kdtree.h"

//filter 
#include "pcl/filters/voxel_grid.h"                  //体素滤波
#include "pcl/filters/bilateral.h"                   
#include "pcl/filters/impl/bilateral.hpp"            //双边滤波
#include "pcl/filters/passthrough.h"                 //直通滤波
#include "pcl/filters/radius_outlier_removal.h"      //半径滤波
#include "pcl/filters/statistical_outlier_removal.h" //统计滤波
#include "pcl/filters/uniform_sampling.h"            //随机采样
#include "pcl/filters/conditional_removal.h"         //条件滤波
#include "CSF.h"                                     //csf滤波

//gpu和cuda的部分，加速法线计算和直通体素滤波效率
#include "pcl/gpu/octree/octree.hpp"
#include "pcl/gpu/features/features.hpp"
#include "cuda_runtime.h"
#include "cudaFilter.h"
#include "pcl/search/impl/kdtree.hpp"


typedef pcl::PointXYZ PointT;
typedef pcl::PointXYZI PointI;
typedef pcl::PointNormal PointTN;
typedef pcl::Normal PointN;
typedef pcl::PointXYZINormal PointIN;
// typedef csf::PointCloud csf;

int modol_int;
char modol;
const std::string read_backname=".pcd";
const std::string save_backname=".ply";
std::string file_directory;
std::string save_path;
double mlsradius=0.03;
float downlimits=0.3;
float uplimits=2.0;
double radius=0.1;
float inradius=10;
float leaf=0.01f;
float meank=50;
float stddewmuthresh=1.0;
float resolution=1.0;
float threshold=3;
float rigidness=0.5;
float time_step=0.65;
int ksearch=20;
double Mu=2.5;
int nearneighbor=100;
double gp3radius=0.2;
int dim=2;

//体素滤波
void voxelfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float leaf)
{
    pcl::VoxelGrid<PointI>::Ptr voxel_filter(new pcl::VoxelGrid<PointI>);
    voxel_filter->setInputCloud(inputcloud);
    voxel_filter->setLeafSize(leaf,leaf,leaf);
    voxel_filter->filter(*outputcloud);
    ROS_INFO("voxel filter finish!outputcloud:%zu\n",outputcloud->size());
}

//利用cuda的体素滤波，效果感觉不好
// void cuda_filter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float leaf)
// {
//     cudaStream_t stream=NULL;
//     cudaStreamCreate(&stream);
    
//     unsigned int nCount=inputcloud->width*inputcloud->height;
//     float *inputdata=(float *)inputcloud->points.data();

//     outputcloud->height=1;
//     outputcloud->width=nCount;
//     outputcloud->points.resize(outputcloud->width*outputcloud->height);

//     float *outputdata=(float *)outputcloud->points.data();
//     memset(outputdata,0,sizeof(float)*4*nCount);

//     float *input=NULL;
//     cudaMallocManaged(&input,sizeof(float)*4*nCount,cudaMemAttachHost);
//     cudaStreamAttachMemAsync(stream,input);
//     cudaMemcpyAsync(input,inputdata,sizeof(float)*4*nCount,cudaMemcpyHostToDevice,stream);
//     cudaStreamSynchronize(stream);

//     float *output=NULL;
//     cudaMallocManaged(&output,sizeof(float)*4*nCount,cudaMemAttachHost);
//     cudaStreamAttachMemAsync(stream,output);
//     cudaStreamSynchronize(stream);

//     cudaFilter filter(stream);
//     FilterType_t type;
//     FilterParam_t setp;
    
    
//     ROS_INFO("START FOR VOXEL FILTER!");
//     unsigned int countleft=0;

//     ROS_INFO("leaf:%.2f\n",leaf);
//     memset(outputdata,0,sizeof(float)*4*nCount);
//     type=VOXELGRID;
//     setp.type=type;
//     setp.voxelX=leaf;
//     setp.voxelY=leaf;
//     setp.voxelZ=leaf;
//     filter.set(setp);

//     cudaDeviceSynchronize();
//     filter.filter(output,&countleft,input,nCount);
//     checkCudaErrors(cudaMemcpyAsync(outputdata,output,sizeof(float)*4*countleft,cudaMemcpyDeviceToHost,stream));
//     checkCudaErrors(cudaDeviceSynchronize());

//     outputcloud->width=countleft;
//     outputcloud->height=1;
//     outputcloud->resize(outputcloud->width*outputcloud->height);

//     for(std::size_t i=0;i<outputcloud->size();++i)
//     {
//         outputcloud->points[i].x=outputdata[4*i+0];
//         outputcloud->points[i].y=outputdata[4*i+1];
//         outputcloud->points[i].z=outputdata[4*i+2];
//         outputcloud->points[i].intensity=outputdata[4*i+3];
//     }
//     ROS_INFO("FINISH VOXEL FILTER!LEFT COLOUD:%zu\n",outputcloud->size());
    
//     cudaFree(input);
//     cudaFree(output);
//     cudaStreamDestroy(stream);
// }

//双边滤波，所需点云的稠密度
//may no use,if you wanne try to use it ,have to pay attention to the type "PointI"
void bilateralfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float stddev,float halfsize)
{
    pcl::search::KdTree<PointI>::Ptr tree(new pcl::search::KdTree<PointI>);
    pcl::BilateralFilter<PointI>::Ptr bilateral_filter(new pcl::BilateralFilter<PointI>);
    bilateral_filter->setInputCloud(inputcloud);
    bilateral_filter->setSearchMethod(tree);
    bilateral_filter->setStdDev(stddev);
    bilateral_filter->setHalfSize(halfsize);
    bilateral_filter->filter(*outputcloud);
    ROS_INFO("bilateral filter finish!\n");
}

//均匀滤波
void uniformsampling(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float uniform_radius)
{
    pcl::UniformSampling<PointI>::Ptr uniform_filter(new pcl::UniformSampling<PointI>);
    uniform_filter->setInputCloud(inputcloud);
    uniform_filter->setRadiusSearch(uniform_radius);
    uniform_filter->filter(*outputcloud);
    ROS_INFO("uniformsampling filter finish!\n");
}

//直通滤波
void passthroughfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float limit_x,float limit_y)
{
    pcl::PassThrough<PointI>::Ptr passthrough_filter(new pcl::PassThrough<PointI>);
    passthrough_filter->setInputCloud(inputcloud);
    passthrough_filter->setFilterFieldName("z");
    passthrough_filter->setFilterLimits(limit_x,limit_y);
    // passthrough_filter->setFilterLimitsNegative(false);
    passthrough_filter->filter(*outputcloud);
    ROS_INFO("passthrough filter finish!\n");
    ROS_INFO("滤波后点云：%zu\n",outputcloud->points.size());
}

//统计滤波
void statisticalfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float meank,float stddewmuthresh)
{
    pcl::StatisticalOutlierRemoval<PointI>::Ptr statistical_filter(new pcl::StatisticalOutlierRemoval<PointI>);
    statistical_filter->setInputCloud(inputcloud);
    statistical_filter->setMeanK(meank);
    statistical_filter->setStddevMulThresh(stddewmuthresh);
    statistical_filter->filter(*outputcloud);
    ROS_INFO("statistical filter finish!\n");
}
void savepts(pcl::PointCloud<PointI>::Ptr &inputcloud)
{
    std::ofstream file("/home/whj/ljx_file/lvr2/dat/GlobalMap.pts");
    file.is_open();
    // #pragma omp parallel for
    for (const auto &point : inputcloud->points)
    {
        file<<point.x<< " " <<point.y<< " " <<point.z<< " " <<point.intensity<< "\n";
    }
    file.close();
}

//半径滤波
void radiusfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,double radius,float inradius)
{
    pcl::RadiusOutlierRemoval<PointI>::Ptr radius_filter(new pcl::RadiusOutlierRemoval<PointI>);
    radius_filter->setInputCloud(inputcloud);
    radius_filter->setRadiusSearch(radius);
    radius_filter->setMinNeighborsInRadius(inradius);
    radius_filter->filter(*outputcloud);
    radius_filter->setKeepOrganized(true);
    ROS_INFO("radius filter finish!\n");
    ROS_INFO("滤波后点云：%zu\n",outputcloud->points.size());
    pcl::io::savePCDFile("/home/whj/ljx_file/lvr2/dat/GlobalMap.pcd",*outputcloud);
    savepts(outputcloud);
}

//条件滤波
void conditionalfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud)
{
    pcl::ConditionAnd<PointI>::Ptr condition_range(new pcl::ConditionAnd<PointI>());
    condition_range->addComparison(pcl::FieldComparison<PointI>::ConstPtr (new pcl::FieldComparison<PointI>("z",pcl::ComparisonOps::GT,0.0)));
    condition_range->addComparison(pcl::FieldComparison<PointI>::ConstPtr (new pcl::FieldComparison<PointI>("z",pcl::ComparisonOps::LT,0.8)));
    pcl::ConditionalRemoval<PointI> condition_filter;
    condition_filter.setCondition(condition_range);
    condition_filter.setInputCloud(inputcloud);
    condition_filter.setKeepOrganized(true);
    condition_filter.filter(*outputcloud);
    ROS_INFO("condition filter finish!\n");
    // condition_filter->setInputCloud(inputcloud);
}

//csf滤波
void csffilter(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,float resolution,
float threshold,float rigidness,float time_step)
{
    std::vector<csf::Point> csf_points;
    for(const auto & p:inputcloud->points)
    {
        csf_points.emplace_back(p.x,p.y,p.z);
    }
    CSF csf_fliter;
    csf_fliter.setPointCloud(csf_points);
    csf_fliter.params.bSloopSmooth=false;//布料是否使用平滑处理。开启后可以减少噪声，但可能会导致地面细节丢失
    csf_fliter.params.cloth_resolution=resolution;
    csf_fliter.params.rigidness=rigidness;
    csf_fliter.params.time_step=time_step;
    csf_fliter.params.class_threshold=threshold;

    std::vector<int> groud_indices,non_groud_indices;
    csf_fliter.do_filtering(groud_indices,non_groud_indices);

    for (int index : groud_indices)
    {
        pcl::PointXYZI point;
        point.x=inputcloud->points[index].x;
        point.y=inputcloud->points[index].y;
        point.z=inputcloud->points[index].z;
        point.intensity=0.0f;
        outputcloud->points.emplace_back(point);
    }
    
        for (int index : non_groud_indices)
    {
        pcl::PointXYZI point;
        point.x=inputcloud->points[index].x;
        point.y=inputcloud->points[index].y;
        point.z=inputcloud->points[index].z;
        point.intensity=1.0f;
        outputcloud->points.emplace_back(point);
    }

    ROS_INFO("CSF filter finish!");
}

//最小二乘平滑处理
void mls_smoothing(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointI>::Ptr &outputcloud,
pcl::search::KdTree<PointI>::Ptr kdtree,double mlsradius)
{
    pcl::MovingLeastSquares<PointI,PointI>::Ptr mls(new pcl::MovingLeastSquares<PointI,PointI>);
    mls->setComputeNormals(false);//是否计算法线,贪婪三角那算法线，这里就不用了
    mls->setInputCloud(inputcloud);
    mls->setSearchMethod(kdtree);
    mls->setSearchRadius(mlsradius);
    mls->setPolynomialOrder(2);//二阶拟合
    mls->setNumberOfThreads(12 );

    // mls->setUpsamplingMethod(pcl::MovingLeastSquares<PointI, PointI>::SAMPLE_LOCAL_PLANE);
    // mls->setUpsamplingRadius(mlsradius * 0.5);  // 上采样半径
    // mls->setUpsamplingStepSize(mlsradius * 0.3); // 步长
    // mls->setPointDensity(static_cast<int>(1.0 / (mlsradius * mlsradius)));

    mls->process(*outputcloud);
    ROS_INFO("moving least squares finish!\n");
    ROS_INFO("滤波后点云：%zu\n",outputcloud->points.size());
}

//贪婪三角投影三角化
void tranglemesh(pcl::PointCloud<PointI>::Ptr &inputcloud,pcl::PointCloud<PointT>::Ptr &point_xyz,pcl::search::KdTree<PointT>::Ptr &tkdtree,pcl::search::KdTree<PointIN>::Ptr &tntree,
pcl::PointCloud<PointN>::Ptr &cpu_normals,pcl::PointCloud<PointIN>::Ptr &normal_cloud,int Ksearch,float Mu,int nearneighbor,double gp3radius)
{
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::ratio<1, 1000>> time_span =
    std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t2 - t1);
    std::chrono::duration<double, std::ratio<1, 1000>> time_span2 =
    std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t3 - t2);
    t1 = std::chrono::steady_clock::now();

    point_xyz->reserve(inputcloud->size());
    cpu_normals->resize(inputcloud->size());
    normal_cloud->resize(inputcloud->size());
    #pragma omp parallel for num_threads(8)
    for(size_t i = 0; i < inputcloud->size(); ++i)
    {
        const auto &pt = inputcloud->points[i];
        point_xyz->points[i] = PointT(pt.x, pt.y, pt.z);
    }
    // for(const auto &pt : *inputcloud)
    // {
    //     point_xyz->emplace_back(pt.x,pt.y,pt.z);
    // }//转化输入的点云为xyz形式，去除强度i，为了后续gpu计算法线
    pcl::gpu::NormalEstimation::PointCloud estimation_gpu_cloud;
    estimation_gpu_cloud.upload(point_xyz->points);//上传点云到gpu的内存
    pcl::gpu::NormalEstimation gpu_normal_estimation;
    gpu_normal_estimation.setInputCloud(estimation_gpu_cloud);
    // gpu_normal_estimation.setRadiusSearch(gp3radius * 0.5, Ksearch); // 直接设置参数
    tkdtree->setInputCloud(point_xyz);

    size_t cloud_size=point_xyz->points.size();
    std::vector<float> dists;
    std::vector<std::vector<int>> neighbors;
    std::vector<int> sizes;
    neighbors.resize(cloud_size);
    sizes.resize(cloud_size);
    // #pragma omp parallel for //共享内存，并行运行for循环
    for (int i=0; i<cloud_size; ++i)
    {
        tkdtree->nearestKSearch(point_xyz->points[i],Ksearch,neighbors[i],dists);
        sizes[i]=(int)neighbors[i].size();
    }
    int max_nn_size=*max_element(sizes.begin(),sizes.end());
    std::vector<int> temp_neighbot(max_nn_size*point_xyz->size());
    pcl::gpu::PtrStep<int> ps(&temp_neighbot[0],max_nn_size*pcl::gpu::PtrStep<int>::elem_size);
    #pragma omp parallel for
    for (size_t i=0; i<cloud_size; ++i)
    {
        std::copy(neighbors[i].begin(),neighbors[i].end(),ps.ptr(i));
    }
    pcl::gpu::NeighborIndices indices;
    indices.upload(temp_neighbot,sizes,max_nn_size);
    pcl::gpu::NormalEstimation::Normals normals;//创造一个gpu类的法线类型
    // gpu_normal_estimation.compute(normals);
    pcl::gpu::NormalEstimation::computeNormals(estimation_gpu_cloud,indices,normals);//计算法线
    std::vector<pcl::gpu::Octree::PointType> host_normals;
    normals.download(host_normals);
    cpu_normals->resize(host_normals.size());
    #pragma omp parallel for num_threads(8)
    for (size_t i=0; i<normals.size(); ++i)
    {
        cpu_normals->points[i].normal_x=host_normals[i].x;
        cpu_normals->points[i].normal_y=host_normals[i].y;
        cpu_normals->points[i].normal_z=host_normals[i].z;
    }

    pcl::concatenateFields(*inputcloud,*cpu_normals,*normal_cloud);//把法线与输入点云合并
    // pcl::NormalEstimation<PointTN,PointN>::Ptr normal_estimation(new pcl::NormalEstimation<PointTN,PointN>);
    // kdtree->setInputCloud(inputcloud);
    // normal_estimation->setInputCloud(inputcloud);
    // normal_estimation->setSearchMethod(kdtree);
    // normal_estimation->setKSearch(Ksearch);
    // normal_estimation->compute(*normal);

    // pcl::concatenateFields(*inputcloud,*normal,*normal_cloud);
    t2 = std::chrono::steady_clock::now();
    tntree->setInputCloud(normal_cloud);
    pcl::GreedyProjectionTriangulation<PointIN>::Ptr gp3(new pcl::GreedyProjectionTriangulation<PointIN>);
    pcl::PolygonMesh triangles;

    gp3->setMu(Mu);
    gp3->setSearchRadius(gp3radius);
    gp3->setMaximumNearestNeighbors(nearneighbor);
    gp3->setMaximumSurfaceAngle(M_PI/3);//60°
    gp3->setMinimumAngle(M_PI/36);
    gp3->setMaximumAngle(2*M_PI/3);
    gp3->setNormalConsistency(true);

    gp3->setInputCloud(normal_cloud);
    gp3->setSearchMethod(tntree);
    gp3->reconstruct(triangles);
    std::vector<int> parts=gp3->getPartIDs();
    std::vector<int> states=gp3->getPointStates();

    t3 = std::chrono::steady_clock::now();
    pcl::io::savePLYFile(save_path+"GlobalMap"+save_backname,triangles);
    ROS_INFO("finish to translte pcd to tranglemesh!");
    time_span = std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t2 - t1);
    time_span2 = std::chrono::duration_cast<std::chrono::duration<double, std::ratio<1, 1000>>>(t3 - t2);
    ROS_INFO("%.2f,%.2f",time_span.count(),time_span2.count());
}


int main(int argc, char *argv[])
{
    setlocale(LC_ALL,"");
    ros::init(argc,argv,"tranglemesh_gpu");
    ros::NodeHandle nh;

    nh.param("/modol_int",modol_int,static_cast<int>('r'));
    nh.param("/file_directory",file_directory,std::string("/home/whj/ch_files/auto_driver/map/lio_sam_map/"));
    nh.param("/save_path",save_path,std::string("/home/whj/ch_files/auto_driver/map/lio_sam_map/"));
    nh.param("/mlsradius",mlsradius,0.03);
    nh.param("/downlimits",downlimits,0.3f);
    nh.param("/uplimits",uplimits,2.0f);
    nh.param("/radius",radius,0.1);
    nh.param("/inradius",inradius,10.0f);
    nh.param("/leaf",leaf,0.1f);
    nh.param("/meank",meank,50.0f);
    nh.param("/stddewmuthresh",stddewmuthresh,1.0f);
    nh.param("/resolution",resolution,1.0f);
    nh.param("/threshold",threshold,3.0f);
    nh.param("/rigidness",rigidness,0.5f);
    nh.param("/time_step",time_step,0.65f);
    nh.param("/ksearch",ksearch,20);
    nh.param("/Mu",Mu,2.5);
    nh.param("/nearneighbor",nearneighbor,100);
    nh.param("/gp3radius",gp3radius,0.2);
    nh.param("/dim",dim,2);

    pcl::PointCloud<PointI>::Ptr cloud(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr first_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr halfone_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr second_cloud_filter(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointT>::Ptr point_xyz(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointI>::Ptr mls_cloud(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointN>::Ptr normal(new pcl::PointCloud<PointN>);
    pcl::PointCloud<PointIN>::Ptr normal_cloud(new pcl::PointCloud<PointIN>);
    pcl::PointCloud<PointN>::Ptr cpu_normals(new pcl::PointCloud<PointN>);
    pcl::search::KdTree<PointI>::Ptr tree1(new pcl::search::KdTree<PointI>);
    pcl::search::KdTree<PointT>::Ptr tree2(new pcl::search::KdTree<PointT>);
    pcl::search::KdTree<PointIN>::Ptr tree3(new pcl::search::KdTree<PointIN>);

    //校验传入的pcd文件是否存在
    // pcl::io::loadPCDFile(file_directory+"GlobalMap"+read_backname,*cloud);只需调用一次
    if ((pcl::io::loadPCDFile(file_directory+"GlobalMap"+read_backname,*cloud))==-1)
    {
        ROS_INFO("couldn`t read the pcd file,please cheak the path!\n");
        return -1;
    }
    
    ROS_INFO("滤波前点云数量：%zu\n",cloud->points.size());

    if (cloud->points.size()>4e6)
    {
        modol=static_cast<char>('r');
    }
    else
    {
        modol=static_cast<char>(modol_int);
    }
    // modol=static_cast<char>(modol_int);
    std::string cmd="-"+std::string(1,modol);

    //分配滤波算法，对于无序点云的滤波,具体参数再说
    if (strcmp(cmd.c_str(),"-r")==0)//-r表示直通滤波+半径滤波的组合
    {
        passthroughfilter(cloud,first_cloud_filter,downlimits,uplimits);
        radiusfilter(first_cloud_filter,second_cloud_filter,radius,inradius);
    }
    else if (strcmp(cmd.c_str(),"-c")==0)//-c表示体素滤波与统计滤波的组合
    {
        voxelfilter(cloud,first_cloud_filter,leaf);
        statisticalfilter(first_cloud_filter,second_cloud_filter,meank,stddewmuthresh);
    }
    else if (strcmp(cmd.c_str(),"-t")==0)//-t表示半径滤波与统计滤波的组合
    {
        radiusfilter(cloud,first_cloud_filter,radius,inradius);
        statisticalfilter(first_cloud_filter,second_cloud_filter,meank,stddewmuthresh);
    }
    else if (strcmp(cmd.c_str(),"-p")==0)//-p表示半径滤波与体素滤波的组合
    {
        voxelfilter(cloud,first_cloud_filter,leaf);
        radiusfilter(first_cloud_filter,second_cloud_filter,radius,inradius);
    }
    else if (strcmp(cmd.c_str(),"-s")==0)//csf、体素、半径滤波
    {
        voxelfilter(cloud,first_cloud_filter,leaf);
        radiusfilter(first_cloud_filter,halfone_cloud_filter,radius,inradius);
        csffilter(halfone_cloud_filter,second_cloud_filter,resolution,threshold,rigidness,time_step);
    }
    else//校验是否传入了选择滤波组合的指令
    {
        ROS_INFO("error to load the command!,please check the paramsfiles!");
        return -1;
    }
    
    //对滤波后的点云数据进行最小二乘平滑处理
    mls_smoothing(second_cloud_filter,mls_cloud,tree1,mlsradius);

    //使用贪婪三角投影三角化点云地图
    tranglemesh(mls_cloud,point_xyz,tree2,tree3,normal,normal_cloud,ksearch,Mu,nearneighbor,gp3radius);

    return 0;
}
