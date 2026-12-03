## 本地开发端口约定

本地开发统一采用以下端口：

| 服务 | 容器端口 | 宿主机端口 | 用途 |
|---|---|---|---|
| PostgreSQL | 5432 | 5432 | 业务数据库 |
| Redis | 6379 | 6379 | 缓存和协调 |
| Elasticsearch HTTP | 9200 | 9200 | REST API |
| Elasticsearch Transport | 9300 | 不映射 | 集群内部通信 |
| Milvus | 19530 | 19530 | 向量数据库 |
| Milvus Web UI | 9091 | 9091 | 管理界面 |
| MinIO API | 9000 | 9000 | Milvus 对象存储 |
| MinIO Console | 9001 | 9001 | 对象存储管理 |


所有对外端口都只绑定 127.0.0.1，避免开发环境的数据库直接暴露到局域网或公网。